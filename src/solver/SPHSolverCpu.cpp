/// @file SPHSolverCpu.cpp
#include "solver/SPHSolverCpu.h"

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

        void updatePressure(SPHParticle& particle) noexcept
        {
            particle.setPressure(computeSPHPressure(
                particle.density(), particle.referenceDensity(), particle.soundSpeed()));
        }

        SPHAcousticPair acousticCoefficients(const SPHParticle& first, const SPHParticle& second) noexcept
        {
            return SPHAcousticPair(first.referenceDensity(), second.referenceDensity(),
                first.soundSpeed(), second.soundSpeed());
        }
    } // namespace

    void SPHSolverCpu::requireConfiguration() const
    {
        if (initialized_)
        {
            throw std::logic_error("Configure the SPH solver before initialization.");
        }
    }

    void SPHSolverCpu::setDomain(const Vec3& minimum, const Vec3& maximum)
    {
        requireConfiguration();
        if (!hasIncreasingBounds(minimum, maximum))
        {
            throw std::invalid_argument("The SPH domain requires finite, increasing bounds.");
        }
        minimum_ = minimum;
        maximum_ = maximum;
    }

    void SPHSolverCpu::setGravity(const Vec3& gravity)
    {
        requireConfiguration();
        if (!isFinite(gravity))
        {
            throw std::invalid_argument("SPH gravity must be finite.");
        }
        gravity_ = gravity;
    }

    void SPHSolverCpu::setReferenceVelocity(Real referenceVelocity)
    {
        requireConfiguration();
        if (!isFinite(referenceVelocity) || referenceVelocity < 0)
        {
            throw std::invalid_argument("The SPH reference velocity must be finite and nonnegative.");
        }
        referenceVelocity_ = referenceVelocity;
    }

    std::size_t SPHSolverCpu::addParticle(const SPHParticle& particle)
    {
        requireConfiguration();
        if (!particle.isValid())
        {
            throw std::invalid_argument("Supply valid SPH particle properties and initial state.");
        }
        return particles_.add(particle);
    }

    void SPHSolverCpu::initialize()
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
            minimumSmoothingLength = std::min(minimumSmoothingLength, h);
            // Particle setup has validated a strictly positive reference density.
            maximumKinematicViscosity = std::max(maximumKinematicViscosity,
                particle.dynamicViscosity() / particle.referenceDensity());
            const Real selfWeight = particle.referenceVolume() * computeSPHKernelValue(0, h);
            const Real derivative = computeSPHKernelDerivative(h, h);
            if (!isFinite(selfWeight) || selfWeight <= 0 || !isFinite(derivative))
            {
                throw std::invalid_argument("An SPH particle length produces an unrepresentable kernel.");
            }
        }
        minimumSmoothingLength_ = minimumSmoothingLength;
        // A nonempty fluid and validated positive particle lengths make this denominator positive.
        viscousSpeed_ = maximumKinematicViscosity / minimumSmoothingLength_;
        stageParticles_.resizeHost(particles_.size());
        pressureDissipation_.resize(particles_.size());
        stagePressureDissipation_.resize(particles_.size());
        for (std::size_t index = 0; index < particles_.size(); ++index)
        {
            auto& particle = particles_.host(index);
            updatePressure(particle);
            if (!isFinite(particle.pressure()))
            {
                throw std::invalid_argument("An initial SPH pressure is not representable.");
            }
            particle.setDensityRate(0);
        }

        neighborhood_.rebuildFluid(particles_);
        prepareAdvection();
        updateDiagnostics(particles_, neighborhood_, pressureDissipation_, densitySummation_);
        advectionTimeRemaining_ = timeStepLimits_.advection;
        initialized_ = true;
    }

    void SPHSolverCpu::TimeStepSignals::include(const SPHParticle& particle, const Vec3& carriedForce) noexcept
    {
        const Real speed = norm(particle.velocity());
        acousticVelocity = std::max(acousticVelocity, particle.soundSpeed() + speed);
        velocity = std::max(velocity, speed);
        squaredAcceleration = std::max(squaredAcceleration,
            normSquared(particle.inverseMass() * carriedForce));
    }

    SPHSolverCpu::TimeStepLimits SPHSolverCpu::computeTimeStepLimits(const TimeStepSignals& signals) const noexcept
    {
        const Real h = minimumSmoothingLength_;
        // The maximum squared acceleration is nonnegative. Take its roots after the reduction.
        const Real accelerationSpeed = 2 * std::sqrt(h) * std::sqrt(std::sqrt(signals.squaredAcceleration));
        const Real acousticSpeed = std::max(signals.acousticVelocity, accelerationSpeed);
        const Real advectionSpeed = std::max({referenceVelocity_, signals.velocity, accelerationSpeed, viscousSpeed_});
        // The fluid is nonempty and setup validates strictly positive sound speeds.
        const Real acousticLimit = k_acousticCfl * h / acousticSpeed;
        const Real advectionLimit = advectionSpeed > 0
            ? k_advectionCfl * h / advectionSpeed
            : std::numeric_limits<Real>::infinity();
        return {acousticLimit, advectionLimit};
    }

    Real SPHSolverCpu::step(Real maximumTimeStep)
    {
        const bool refreshAdvection = advectionTimeRemaining_ <= std::numeric_limits<Real>::epsilon() * time_;
        if (refreshAdvection)
        {
            prepareAdvection();
        }
        const TimeStepLimits limits = timeStepLimits_;
        const Real advectionBudget = refreshAdvection ? limits.advection :
            std::min(advectionTimeRemaining_, limits.advection);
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

    void SPHSolverCpu::advanceTo(Real targetTime)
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
            const Real remaining = targetTime - time_;
            const Real accepted = step(remaining);
            if (accepted == remaining)
            {
                time_ = targetTime;
            }
        }
    }

    void SPHSolverCpu::prepareAdvection()
    {
        // Reserve before replacing the held forces or stencil.
        acousticPairs_.reserve(neighborhood_.pairs().size());
        advectionVolumes_.resize(particles_.size());
        priorForces_.resize(particles_.size());
        for (std::size_t index = 0; index < particles_.size(); ++index)
        {
            const auto& particle = particles_.host(index);
            // Initialization and each accepted acoustic step validate a positive current density.
            advectionVolumes_[index] = particle.mass() / particle.density();
            priorForces_[index] = particle.mass() * gravity_;
        }

        acousticPairs_.clear();
        for (const auto& [firstIndex, secondIndex] : neighborhood_.pairs())
        {
            const auto& first = particles_.host(firstIndex);
            const auto& second = particles_.host(secondIndex);
            const Vec3 separation = first.position() - second.position();
            const Real distance = displacementLength(separation);
            if (distance == 0)
            {
                continue;
            }

            const Real h = computeSPHPairSmoothingLength(first.smoothingLength(), second.smoothingLength());
            const Real derivative = computeSPHKernelDerivative(distance, h);
            acousticPairs_.push_back({firstIndex, secondIndex, separation / distance, derivative,
                acousticCoefficients(first, second)});
            const Real viscosity = computeSPHPairViscosity(first.dynamicViscosity(), second.dynamicViscosity());
            const Real volumeProduct = advectionVolumes_[firstIndex] * advectionVolumes_[secondIndex];
            const Vec3 viscousForce = computeSPHViscousForce(first.velocity() - second.velocity(),
                viscosity, derivative, distance, h, volumeProduct);
            priorForces_[firstIndex] += viscousForce;
            priorForces_[secondIndex] -= viscousForce;
        }

        TimeStepSignals signals;
        for (std::size_t index = 0; index < particles_.size(); ++index)
        {
            signals.include(particles_.host(index), priorForces_[index] + pressureDissipation_[index]);
        }
        timeStepLimits_ = computeTimeStepLimits(signals);
    }

    void SPHSolverCpu::advancePressureHalf(Real timeStep)
    {
        const Real halfStep = 0.5 * timeStep;
        for (std::size_t index = 0; index < particles_.size(); ++index)
        {
            const auto& completed = particles_.host(index);
            auto& stage = stageParticles_.host(index);
            stage = completed;
            stage.setDensity(completed.density() + halfStep * completed.densityRate());
            stage.setPosition(completed.position() + halfStep * completed.velocity());
            updatePressure(stage);
            stage.setForce(priorForces_[index] + pressureDissipation_[index]);
            stage.setDensityRate(0);
        }

        // As in CK, pressure adds to the dissipative force carried from the preceding density half.
        for (const auto& pair : acousticPairs_)
        {
            auto& first = stageParticles_.host(pair.first);
            auto& second = stageParticles_.host(pair.second);
            const Real firstVolume = advectionVolumes_[pair.first];
            const Real secondVolume = advectionVolumes_[pair.second];
            const Vec3 gradient = pair.kernelDerivative * pair.direction;
            const Real pressure = pair.acoustic.averagePressure(first.pressure(), second.pressure());
            const Vec3 force = (-2 * firstVolume * secondVolume * pressure) * gradient;
            first.addForce(force);
            second.addForce(-force);

            const Real pressureJumpRate = pair.kernelDerivative *
                pair.acoustic.dissipativeVelocityJump(first.pressure() - second.pressure());
            first.setDensityRate(first.densityRate() + first.density() * secondVolume * pressureJumpRate);
            second.setDensityRate(second.densityRate() - second.density() * firstVolume * pressureJumpRate);
        }
        for (std::size_t index = 0; index < stageParticles_.size(); ++index)
        {
            auto& particle = stageParticles_.host(index);
            particle.setVelocity(particle.velocity() + (timeStep * particle.inverseMass()) * particle.force());
        }
    }

    SPHSolverCpu::TimeStepLimits SPHSolverCpu::advanceDensityHalf(Real timeStep)
    {
        const Real halfStep = 0.5 * timeStep;
        for (std::size_t index = 0; index < stageParticles_.size(); ++index)
        {
            auto& particle = stageParticles_.host(index);
            particle.setPosition(particle.position() + halfStep * particle.velocity());
        }

        std::fill(stagePressureDissipation_.begin(), stagePressureDissipation_.end(), Vec3{});
        for (const auto& pair : acousticPairs_)
        {
            auto& first = stageParticles_.host(pair.first);
            auto& second = stageParticles_.host(pair.second);
            const Real firstVolume = advectionVolumes_[pair.first];
            const Real secondVolume = advectionVolumes_[pair.second];
            const Real firstVelocity = dot(first.velocity(), pair.direction);
            const Real secondVelocity = dot(second.velocity(), pair.direction);
            const Real averageVelocity = pair.acoustic.averageNormalVelocity(firstVelocity, secondVelocity);

            const Real firstDivergence = 2 * secondVolume * pair.kernelDerivative * (firstVelocity - averageVelocity);
            const Real secondDivergence = 2 * firstVolume * pair.kernelDerivative * (averageVelocity - secondVelocity);
            first.setDensityRate(first.densityRate() + first.density() * firstDivergence);
            second.setDensityRate(second.densityRate() + second.density() * secondDivergence);

            // CK projects along x_i - x_j. Its positive jump activates damping for separating particles.
            const Real pressureJump = pair.acoustic.dissipativePressureJump(firstVelocity - secondVelocity);
            const Vec3 force = (firstVolume * secondVolume * pair.kernelDerivative * pressureJump) * pair.direction;
            stagePressureDissipation_[pair.first] += force;
            stagePressureDissipation_[pair.second] -= force;
        }

        TimeStepSignals signals;
        for (std::size_t index = 0; index < stageParticles_.size(); ++index)
        {
            auto& particle = stageParticles_.host(index);
            const Real density = particle.density() + halfStep * particle.densityRate();
            // The published density is the divisor for particle volume.
            if (!isFinite(density) || density <= 0)
            {
                throw std::runtime_error("The SPH density half produced a nonpositive or nonfinite density.");
            }
            particle.setDensity(density);
            // Report the endpoint EOS pressure. The next pressure half evaluates its own pressure.
            updatePressure(particle);
            signals.include(particle, priorForces_[index] + stagePressureDissipation_[index]);
        }
        return computeTimeStepLimits(signals);
    }

    void SPHSolverCpu::advanceAcousticStep(Real timeStep)
    {
        // Like the CK displacement buffer, these drifts leave the advection geometry and volumes fixed.
        advancePressureHalf(timeStep);
        const TimeStepLimits nextLimits = advanceDensityHalf(timeStep);
        stageNeighborhood_.rebuildFluid(stageParticles_);
        updateDiagnostics(stageParticles_, stageNeighborhood_, stagePressureDissipation_, stageDensitySummation_);

        for (std::size_t index = 0; index < particles_.size(); ++index)
        {
            particles_.host(index) = stageParticles_.host(index);
        }
        pressureDissipation_.swap(stagePressureDissipation_);
        std::swap(neighborhood_, stageNeighborhood_);
        densitySummation_.swap(stageDensitySummation_);
        timeStepLimits_ = nextLimits;
    }

    void SPHSolverCpu::updateDiagnostics(SPHParticleStorage& particles, const SPHNeighborhood& neighborhood,
        const std::vector<Vec3>& carriedDissipation, std::vector<Real>& densitySummation) const
    {
        // Public forces and gradient sums describe the published positions. The acoustic halves use their
        // own fixed advection stencil and a separate carried force.
        for (std::size_t index = 0; index < particles.size(); ++index)
        {
            auto& particle = particles.host(index);
            particle.setForce(priorForces_[index] + carriedDissipation[index]);
            particle.setKernelGradientSum({});
        }
        for (const auto& [firstIndex, secondIndex] : neighborhood.pairs())
        {
            auto& first = particles.host(firstIndex);
            auto& second = particles.host(secondIndex);
            const Vec3 separation = first.position() - second.position();
            const Real distance = displacementLength(separation);
            if (distance == 0)
            {
                continue;
            }

            const Real h = computeSPHPairSmoothingLength(first.smoothingLength(), second.smoothingLength());
            const Vec3 gradient = computeSPHKernelDerivative(distance, h) * (separation / distance);
            // Initialization and the density half establish positive density before this division.
            const Real firstVolume = first.mass() / first.density();
            const Real secondVolume = second.mass() / second.density();
            const Real pressure = acousticCoefficients(first, second).averagePressure(first.pressure(), second.pressure());
            const Vec3 force = (-2 * firstVolume * secondVolume * pressure) * gradient;
            first.addForce(force);
            second.addForce(-force);
            first.setKernelGradientSum(first.kernelGradientSum() + secondVolume * gradient);
            second.setKernelGradientSum(second.kernelGradientSum() - firstVolume * gradient);
        }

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
            if (!isFinite(densitySummation[index]) || !isFinite(particle.pressure()) || !isFinite(particle.force()) ||
                !isFinite(particle.densityRate()) || !isFinite(particle.kernelGradientSum()))
            {
                throw std::runtime_error("An SPH integration stage produced nonfinite diagnostics.");
            }
        }
    }
} // namespace fundem
