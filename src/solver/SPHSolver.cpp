/// @file SPHSolver.cpp
#include "solver/SPHSolver.h"

#include "execution/sharedCore/sphFluidFunction.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace fundem
{
    namespace
    {
        constexpr Real k_acousticCfl = 0.6;
        constexpr Real k_advectionCfl = 0.25;

        bool hasIncreasingBounds(const Vec3& minimum, const Vec3& maximum) noexcept
        {
            return isFinite(minimum) && isFinite(maximum) &&
                minimum.x < maximum.x && minimum.y < maximum.y && minimum.z < maximum.z;
        }

        Real displacementLength(const Vec3& displacement) noexcept
        {
            return std::hypot(displacement.x, displacement.y, displacement.z);
        }

        void updatePressure(SPHParticle& particle)
        {
            const Real density = particle.density();
            const Real pressure = computeSPHPressure(density, particle.referenceDensity(), particle.soundSpeed());
            if (!isFinite(density) || density <= 0 || !isFinite(pressure) ||
                !isFinite(particle.position()) || !isFinite(particle.velocity()))
            {
                throw std::runtime_error("An SPH integration stage produced an invalid state.");
            }
            particle.setPressure(pressure);
        }

        void predictParticle(SPHParticle& result, const SPHParticle& start,
            const SPHParticle& derivative, Real timeStep)
        {
            // result may also hold the derivative stage. Capture its required fields first.
            const Vec3 velocity = derivative.velocity();
            const Vec3 acceleration = derivative.inverseMass() * derivative.force();
            const Real densityRate = derivative.densityRate();
            result = start;
            result.setPosition(start.position() + timeStep * velocity);
            result.setVelocity(start.velocity() + timeStep * acceleration);
            result.setDensity(start.density() + timeStep * densityRate);
            updatePressure(result);
        }
    } // namespace

    void SPHSolver::requireConfiguration() const
    {
        if (initialized_)
        {
            throw std::logic_error("Configure the SPH solver before initialization.");
        }
    }

    void SPHSolver::requireInitialized() const
    {
        if (!initialized_)
        {
            throw std::logic_error("Initialize the SPH solver before advancing or reading its time-step limits.");
        }
    }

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
        if (!particle.isValid())
        {
            throw std::invalid_argument("Supply valid SPH particle properties and initial state.");
        }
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
        for (std::size_t index = 0; index < particles_.size(); ++index)
        {
            const auto& particle = particles_.host(index);
            const Vec3& position = particle.position();
            if (position.x < minimum_.x || position.x > maximum_.x ||
                position.y < minimum_.y || position.y > maximum_.y ||
                position.z < minimum_.z || position.z > maximum_.z)
            {
                throw std::invalid_argument("An initial SPH particle is outside the domain.");
            }
            const Real h = particle.smoothingLength();
            const Real selfWeight = particle.referenceVolume() * computeSPHKernelValue(0, h);
            const Real derivative = computeSPHKernelDerivative(h, h);
            if (!isFinite(selfWeight) || selfWeight <= 0 || !isFinite(derivative))
            {
                throw std::invalid_argument("An SPH particle length produces an unrepresentable kernel.");
            }
        }
        stageParticles_.resizeHost(particles_.size());
        for (std::size_t index = 0; index < particles_.size(); ++index)
        {
            auto& particle = particles_.host(index);
            updatePressure(particle);
        }
        evaluateStage(particles_, neighborhood_);
        sumDensity(particles_, neighborhood_, densitySummation_);
        initialized_ = true;
    }

    SPHSolver::TimeStepLimits SPHSolver::computeTimeStepLimits() const
    {
        const Real infinity = std::numeric_limits<Real>::infinity();
        TimeStepLimits limits{infinity, infinity};
        for (std::size_t index = 0; index < particles_.size(); ++index)
        {
            const auto& particle = particles_.host(index);
            const Real h = particle.smoothingLength();
            const Real speed = norm(particle.velocity());
            const Real acceleration = norm(particle.inverseMass() * particle.force());
            const Real accelerationSpeed = 2 * std::sqrt(h) * std::sqrt(acceleration);
            const Real acousticSpeed = std::max(particle.soundSpeed() + speed, accelerationSpeed);
            // Particle setup guarantees positive reference density and h. acousticSpeed is at least
            // the particle's validated positive sound speed.
            const Real viscousSpeed = (particle.dynamicViscosity() / particle.referenceDensity()) / h;
            const Real advectionSpeed = std::max({referenceVelocity_, speed, accelerationSpeed, viscousSpeed});
            limits.acoustic = std::min(limits.acoustic, k_acousticCfl * h / acousticSpeed);
            if (advectionSpeed > 0)
            {
                limits.advection = std::min(limits.advection, k_advectionCfl * h / advectionSpeed);
            }
        }
        return limits;
    }

    SPHSolver::TimeStepLimits SPHSolver::timeStepLimits() const
    {
        requireInitialized();
        return computeTimeStepLimits();
    }

    Real SPHSolver::step(Real maximumTimeStep)
    {
        requireInitialized();
        if (!isFinite(maximumTimeStep) || maximumTimeStep <= 0)
        {
            throw std::invalid_argument("The maximum SPH step must be finite and positive.");
        }
        const TimeStepLimits limits = computeTimeStepLimits();
        const Real advectionBudget = advectionTimeRemaining_ > std::numeric_limits<Real>::epsilon() * time_
            ? std::min(advectionTimeRemaining_, limits.advection)
            : limits.advection;
        const Real timeStep = std::min({maximumTimeStep, limits.acoustic, advectionBudget});
        const Real nextTime = time_ + timeStep;
        if (!isFinite(nextTime) || nextTime <= time_)
        {
            throw std::runtime_error("The SPH time step cannot advance the clock.");
        }

        advanceAcousticStep(timeStep);
        advectionTimeRemaining_ = advectionBudget - timeStep;
        time_ = nextTime;
        return timeStep;
    }

    void SPHSolver::advanceTo(Real targetTime)
    {
        requireInitialized();
        if (!isFinite(targetTime) || targetTime < time_)
        {
            throw std::invalid_argument("The requested SPH endpoint must be finite and at or after the current time.");
        }
        while (time_ < targetTime)
        {
            const Real remaining = targetTime - time_;
            const Real accepted = step(remaining);
            if (accepted == remaining)
            {
                time_ = targetTime;
            }
        }
    }

    void SPHSolver::advanceAcousticStep(Real timeStep)
    {
        const Real halfStep = 0.5 * timeStep;
        for (std::size_t index = 0; index < particles_.size(); ++index)
        {
            const auto& particle = particles_.host(index);
            predictParticle(stageParticles_.host(index), particle, particle, halfStep);
        }
        evaluateStage(stageParticles_, stageNeighborhood_);

        for (std::size_t index = 0; index < particles_.size(); ++index)
        {
            auto& stage = stageParticles_.host(index);
            predictParticle(stage, particles_.host(index), stage, timeStep);
        }
        evaluateStage(stageParticles_, stageNeighborhood_);
        sumDensity(stageParticles_, stageNeighborhood_, stageDensitySummation_);

        for (std::size_t index = 0; index < particles_.size(); ++index)
        {
            particles_.host(index) = stageParticles_.host(index);
        }
        std::swap(neighborhood_, stageNeighborhood_);
        densitySummation_.swap(stageDensitySummation_);
    }

    void SPHSolver::evaluateStage(SPHParticleStorage& particles, SPHNeighborhood& neighborhood) const
    {
        neighborhood.rebuildFluid(particles);

        for (std::size_t index = 0; index < particles.size(); ++index)
        {
            auto& particle = particles.host(index);
            particle.setForce(particle.mass() * gravity_);
            particle.setDensityRate(0);
            particle.setKernelGradientSum({});
        }

        for (const auto& [firstIndex, secondIndex] : neighborhood.pairs())
        {
            auto& first = particles.host(firstIndex);
            auto& second = particles.host(secondIndex);
            const Vec3 separation = second.position() - first.position();
            const Real distance = displacementLength(separation);
            if (distance == 0)
            {
                continue;
            }

            const Vec3 direction = separation / distance;
            const Real h = computeSPHPairSmoothingLength(first.smoothingLength(), second.smoothingLength());
            const Real kernelDerivative = computeSPHKernelDerivative(distance, h);
            // direction is i -> j, while the radial gradient uses x_i - x_j.
            const Real gradientAlongDirection = -kernelDerivative;
            const Vec3 gradient = gradientAlongDirection * direction;
            // updatePressure verifies positive density for both particles before this stage is evaluated.
            const Real firstVolume = first.mass() / first.density();
            const Real secondVolume = second.mass() / second.density();
            const Real volumeProduct = firstVolume * secondVolume;

            const Real firstNormalVelocity = dot(first.velocity(), direction);
            const Real secondNormalVelocity = dot(second.velocity(), direction);
            const auto interface = evaluateSPHAcousticPair(first.pressure(), second.pressure(),
                firstNormalVelocity, secondNormalVelocity, first.referenceDensity(),
                second.referenceDensity(), first.soundSpeed(), second.soundSpeed());
            const Real viscosity = computeSPHPairViscosity(first.dynamicViscosity(), second.dynamicViscosity());
            const Vec3 pressureForce = (-2 * volumeProduct * interface.pressure) * gradient;
            const Vec3 viscousForce = computeSPHViscousForce(first.velocity() - second.velocity(),
                viscosity, kernelDerivative, distance, h, volumeProduct);
            const Vec3 force = pressureForce + viscousForce;
            first.addForce(force);
            second.addForce(-force);

            const Real firstRate = 2 * first.density() * secondVolume * gradientAlongDirection *
                (firstNormalVelocity - interface.normalVelocity);
            const Real secondRate = 2 * second.density() * firstVolume * gradientAlongDirection *
                (interface.normalVelocity - secondNormalVelocity);
            first.setDensityRate(first.densityRate() + firstRate);
            second.setDensityRate(second.densityRate() + secondRate);
            first.setKernelGradientSum(first.kernelGradientSum() + secondVolume * gradient);
            second.setKernelGradientSum(second.kernelGradientSum() - firstVolume * gradient);
        }

        for (std::size_t index = 0; index < particles.size(); ++index)
        {
            const auto& particle = particles.host(index);
            if (!isFinite(particle.force()) || !isFinite(particle.densityRate()) ||
                !isFinite(particle.kernelGradientSum()))
            {
                throw std::runtime_error("An SPH integration stage produced a nonfinite rate.");
            }
        }
    }

    void SPHSolver::sumDensity(const SPHParticleStorage& particles,
        const SPHNeighborhood& neighborhood, std::vector<Real>& densitySummation)
    {
        densitySummation.resize(particles.size());
        for (std::size_t index = 0; index < particles.size(); ++index)
        {
            const auto& particle = particles.host(index);
            Real totalWeight = particle.referenceVolume() * computeSPHKernelValue(0, particle.smoothingLength());
            // addParticle validates positive reference density for each particle, including its neighbors.
            Real compressionSum = totalWeight * (particle.density() / particle.referenceDensity());
            for (const std::size_t neighborIndex : neighborhood.neighbors(index))
            {
                const auto& neighbor = particles.host(neighborIndex);
                const Real h = computeSPHPairSmoothingLength(particle.smoothingLength(), neighbor.smoothingLength());
                const Real distance = displacementLength(neighbor.position() - particle.position());
                const Real weight = neighbor.referenceVolume() * computeSPHKernelValue(distance, h);
                totalWeight += weight;
                compressionSum += weight * (neighbor.density() / neighbor.referenceDensity());
            }
            // Initialization checks the positive self weight, and neighboring kernel weights are nonnegative.
            densitySummation[index] = particle.referenceDensity() * (compressionSum / totalWeight);
            if (!isFinite(densitySummation[index]))
            {
                throw std::runtime_error("The normalized SPH density summation is not finite.");
            }
        }
    }
} // namespace fundem
