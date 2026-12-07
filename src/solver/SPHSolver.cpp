/// @file SPHSolver.cpp
#include "SPHSolver.h"

#include "execution/sharedCore/sphFluidFunction.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fundem
{
    namespace
    {
        constexpr Real k_acousticCfl = 0.6;
        constexpr Real k_advectionCfl = 0.25;

        /// Checks whether each pair of world-coordinate bounds is finite and increasing.
        /// @param minimum Lower bounds [m].
        /// @param maximum Upper bounds [m].
        bool hasIncreasingBounds(const Vec3& minimum, const Vec3& maximum) noexcept
        {
            return isFinite(minimum) && isFinite(maximum) && minimum.x < maximum.x && minimum.y < maximum.y &&
                   minimum.z < maximum.z;
        }
    } // namespace

    void SPHSolver::setDomain(const Vec3& minimum, const Vec3& maximum)
    {
        requireConfiguration();
        if (!hasIncreasingBounds(minimum, maximum))
        {
            throw std::invalid_argument("The SPH domain requires finite, increasing bounds.");
        }
        minimum_ = minimum;
        maximum_ = maximum;
    }

    void SPHSolver::setGravity(const Vec3& gravity)
    {
        requireConfiguration();
        if (!isFinite(gravity))
        {
            throw std::invalid_argument("SPH gravity must be finite.");
        }
        gravity_ = gravity;
    }

    void SPHSolver::setReferenceVelocity(Real referenceVelocity)
    {
        requireConfiguration();
        if (!isFinite(referenceVelocity) || referenceVelocity < 0)
        {
            throw std::invalid_argument("The SPH reference velocity must be finite and nonnegative.");
        }
        referenceVelocity_ = referenceVelocity;
    }

    std::size_t SPHSolver::addParticle(const SPHParticle& particle)
    {
        requireConfiguration();
        return particles_.add(particle);
    }

    void SPHSolver::initialize()
    {
        if (initialized_)
        {
            return;
        }
        if (!hasIncreasingBounds(minimum_, maximum_) || particles_.size() == 0)
        {
            throw std::invalid_argument("Set the SPH domain and add particles before initialization.");
        }
        Real minimumSmoothingLength = std::numeric_limits<Real>::infinity();
        Real maximumKinematicViscosity = 0;
        for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex)
        {
            const auto& particle = particles_.host(particleIndex);
            const Vec3& position = particle.position();
            if (position.x < minimum_.x || position.x > maximum_.x || position.y < minimum_.y ||
                position.y > maximum_.y || position.z < minimum_.z || position.z > maximum_.z)
            {
                throw std::invalid_argument("An initial SPH particle is outside the domain.");
            }
            const Real smoothingLength = particle.smoothingLength();
            minimumSmoothingLength = std::min(minimumSmoothingLength, smoothingLength);
            // SPHParticleStorage::add validates a positive reference density through SPHParticle::isValid.
            maximumKinematicViscosity =
                std::max(maximumKinematicViscosity, particle.dynamicViscosity() / particle.referenceDensity());
            const Real selfWeight = particle.referenceVolume() * computeSPHKernelValue(0, smoothingLength);
            const Real derivative = computeSPHKernelDerivative(smoothingLength, smoothingLength);
            if (!isFinite(selfWeight) || selfWeight <= 0 || !isFinite(derivative))
            {
                throw std::invalid_argument("An SPH particle length produces an unrepresentable kernel.");
            }
        }
        minimumSmoothingLength_ = minimumSmoothingLength;
        // initialize requires a nonempty fluid and SPHParticle::isValid guarantees positive smoothing lengths.
        viscousSpeed_ = maximumKinematicViscosity / minimumSmoothingLength_;
        initializeCpu();
        advectionTimeRemaining_ = timeStepLimits_.advectionTimeStep;
        initialized_ = true;
    }

    Real SPHSolver::step(Real maximumTimeStep)
    {
        const bool isAdvectionIntervalComplete =
            advectionTimeRemaining_ <= std::numeric_limits<Real>::epsilon() * time_;
        prepareAcousticStepCpu(isAdvectionIntervalComplete);
        const TimeStepLimits limits = timeStepLimits_;
        const Real advectionBudget = isAdvectionIntervalComplete
                                         ? limits.advectionTimeStep
                                         : std::min(advectionTimeRemaining_, limits.advectionTimeStep);
        const Real timeStep = std::min({maximumTimeStep, limits.acousticTimeStep, advectionBudget});
        const Real nextTime = time_ + timeStep;
        if (!isFinite(nextTime) || nextTime <= time_)
        {
            throw std::runtime_error("The SPH time step cannot advance the clock.");
        }

        // Keep the same advection geometry and volumes through both CK acoustic halves.
        advancePressureHalfCpu(timeStep);
        TimeStepLimits nextTimeStepLimits;
        advanceDensityHalfCpu(nextTimeStepLimits, timeStep);
        publishAcousticStepCpu(nextTimeStepLimits);
        advectionTimeRemaining_ = advectionBudget - timeStep;
        time_ = nextTime;
        return timeStep;
    }

    void SPHSolver::advanceTo(Real targetTime)
    {
        if (!initialized_)
        {
            throw std::logic_error("Initialize the SPH solver before advancing.");
        }
        if (!isFinite(targetTime) || targetTime < time_)
        {
            throw std::invalid_argument("The requested SPH endpoint must be finite and at or after the current time.");
        }
        while (time_ < targetTime)
        {
            const Real remainingTime = targetTime - time_;
            const Real acceptedTimeStep = step(remainingTime);
            if (acceptedTimeStep == remainingTime)
            {
                time_ = targetTime;
            }
        }
    }

    void SPHSolver::requireConfiguration() const
    {
        if (initialized_)
        {
            throw std::logic_error("Configure the SPH solver before initialization.");
        }
    }

    void SPHSolver::TimeStepSignals::accumulate(const SPHParticle& particle, const Vec3& carriedForce) noexcept
    {
        const Real speed = norm(particle.velocity());
        maximumAcousticVelocity = std::max(maximumAcousticVelocity, particle.soundSpeed() + speed);
        maximumParticleSpeed = std::max(maximumParticleSpeed, speed);
        maximumSquaredAcceleration =
            std::max(maximumSquaredAcceleration, normSquared(particle.inverseMass() * carriedForce));
    }

    void SPHSolver::computeTimeStepLimits(Real& acousticTimeStep,
                                          Real& advectionTimeStep,
                                          const TimeStepSignals& signals) const noexcept
    {
        const Real smoothingLength = minimumSmoothingLength_;
        // The maximum squared acceleration is nonnegative. Take its roots after the reduction.
        const Real accelerationSpeed =
            2 * std::sqrt(smoothingLength) * std::sqrt(std::sqrt(signals.maximumSquaredAcceleration));
        const Real acousticSpeed = std::max(signals.maximumAcousticVelocity, accelerationSpeed);
        const Real advectionSpeed =
            std::max({referenceVelocity_, signals.maximumParticleSpeed, accelerationSpeed, viscousSpeed_});
        // initialize requires a nonempty fluid and SPHParticle::isValid guarantees positive sound speeds.
        acousticTimeStep = k_acousticCfl * smoothingLength / acousticSpeed;
        advectionTimeStep = advectionSpeed > 0 ? k_advectionCfl * smoothingLength / advectionSpeed
                                               : std::numeric_limits<Real>::infinity();
    }

} // namespace fundem
