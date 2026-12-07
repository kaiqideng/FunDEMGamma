/// @file SPHSolverCpu.cpp
#include "SPHSolverCpu.h"

#include "execution/cpu/SPHWallBoundaryCpu.h"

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

        /// Checks whether each pair of world-coordinate bounds is finite and increasing.
        /// @param minimum Lower bounds [m].
        /// @param maximum Upper bounds [m].
        bool hasIncreasingBounds(const Vec3& minimum, const Vec3& maximum) noexcept
        {
            return isFinite(minimum) && isFinite(maximum) && minimum.x < maximum.x && minimum.y < maximum.y &&
                   minimum.z < maximum.z;
        }

        /// Computes the length of the separation between particle positions [m].
        /// @param displacement World-coordinate separation [m].
        Real computeSeparationLength(const Vec3& displacement) noexcept
        {
            return std::hypot(displacement.x, displacement.y, displacement.z);
        }

        /// Writes pressure from the current density and the particle reference state.
        /// @param[in,out] particle Particle supplying the density and receiving the pressure [Pa].
        void updatePressure(SPHParticle& particle) noexcept
        {
            particle.setPressure(
                computeSPHPressure(particle.density(), particle.referenceDensity(), particle.soundSpeed()));
        }

        /// Computes the acoustic coefficients from two particle reference states.
        /// @param firstParticle First particle in canonical pair order.
        /// @param secondParticle Second particle in canonical pair order.
        SPHAcousticPair computeAcousticCoefficients(const SPHParticle& firstParticle,
                                                    const SPHParticle& secondParticle) noexcept
        {
            return SPHAcousticPair(firstParticle.referenceDensity(),
                                   secondParticle.referenceDensity(),
                                   firstParticle.soundSpeed(),
                                   secondParticle.soundSpeed());
        }
    } // namespace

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

    void SPHSolverCpu::setWallBoundary(SPHWallBoundaryCpu& boundary)
    {
        requireConfiguration();
        wallBoundary_ = &boundary;
    }

    void SPHSolverCpu::detachWallBoundary(const SPHWallBoundaryCpu& boundary) noexcept
    {
        if (wallBoundary_ == &boundary)
        {
            wallBoundary_ = nullptr;
            fluidPriorForces_.clear();
            // Discard the combined fluid and wall dissipation history when changing the boundary topology.
            std::fill(pressureDissipationForces_.begin(), pressureDissipationForces_.end(), Vec3{});
            advectionTimeRemaining_ = 0;
        }
    }
    void SPHSolverCpu::evaluateWallLoads(std::vector<Vec3>& forces, std::vector<Vec3>& torques) const
    {
        if (wallBoundary_ == nullptr)
        {
            forces.clear();
            torques.clear();
            return;
        }
        wallBoundary_->evaluateEndpointLoads(forces, torques, particles_, fluidPriorForces_);
    }

    std::size_t SPHSolverCpu::addParticle(const SPHParticle& particle)
    {
        requireConfiguration();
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
        stageParticles_.resizeHost(particles_.size());
        advectionVolumes_.resize(particles_.size());
        priorForces_.resize(particles_.size());
        pressureDissipationForces_.resize(particles_.size());
        stagePressureDissipationForces_.resize(particles_.size());
        for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex)
        {
            auto& particle = particles_.host(particleIndex);
            updatePressure(particle);
            if (!isFinite(particle.pressure()))
            {
                throw std::invalid_argument("An initial SPH pressure is not representable.");
            }
            particle.setDensityRate(0);
        }

        if (wallBoundary_ != nullptr)
        {
            fluidPriorForces_.resize(particles_.size());
            wallBoundary_->initialize(particles_);
        }
        neighborhood_.rebuildFluid(particles_);
        prepareAdvection();
        updateDiagnostics(particles_, densitySummation_, neighborhood_, pressureDissipationForces_);
        advectionTimeRemaining_ = timeStepLimits_.advectionTimeStep;
        initialized_ = true;
    }

    Real SPHSolverCpu::step(Real maximumTimeStep)
    {
        const bool isAdvectionIntervalComplete =
            advectionTimeRemaining_ <= std::numeric_limits<Real>::epsilon() * time_;
        if (isAdvectionIntervalComplete)
        {
            prepareAdvection();
        }
        else if (wallBoundary_ != nullptr && wallBoundary_->requiresAdvectionRefresh())
        {
            refreshWallAdvection();
            updateCompletedTimeStepLimits();
        }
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
            const Real remainingTime = targetTime - time_;
            const Real acceptedTimeStep = step(remainingTime);
            if (acceptedTimeStep == remainingTime)
            {
                time_ = targetTime;
            }
        }
    }

    void SPHSolverCpu::requireConfiguration() const
    {
        if (initialized_)
        {
            throw std::logic_error("Configure the SPH solver before initialization.");
        }
    }

    void SPHSolverCpu::TimeStepSignals::accumulate(const SPHParticle& particle, const Vec3& carriedForce) noexcept
    {
        const Real speed = norm(particle.velocity());
        maximumAcousticVelocity = std::max(maximumAcousticVelocity, particle.soundSpeed() + speed);
        maximumParticleSpeed = std::max(maximumParticleSpeed, speed);
        maximumSquaredAcceleration =
            std::max(maximumSquaredAcceleration, normSquared(particle.inverseMass() * carriedForce));
    }

    void SPHSolverCpu::computeTimeStepLimits(Real& acousticTimeStep,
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

    void SPHSolverCpu::prepareAdvection()
    {
        // Reserve before replacing the held forces or stencil.
        acousticPairs_.reserve(neighborhood_.pairs().size());
        for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex)
        {
            const auto& particle = particles_.host(particleIndex);
            // SPHParticle::isValid and advanceDensityHalf guarantee a positive completed density.
            advectionVolumes_[particleIndex] = particle.mass() / particle.density();
            priorForces_[particleIndex] = particle.mass() * gravity_;
        }

        acousticPairs_.clear();
        for (const auto& [firstParticleIndex, secondParticleIndex] : neighborhood_.pairs())
        {
            const auto& firstParticle = particles_.host(firstParticleIndex);
            const auto& secondParticle = particles_.host(secondParticleIndex);
            const Vec3 separation = firstParticle.position() - secondParticle.position();
            const Real distance = computeSeparationLength(separation);
            if (distance == 0)
            {
                continue;
            }

            const Real smoothingLength =
                computeSPHPairSmoothingLength(firstParticle.smoothingLength(), secondParticle.smoothingLength());
            const Real derivative = computeSPHKernelDerivative(distance, smoothingLength);
            acousticPairs_.push_back({firstParticleIndex,
                                      secondParticleIndex,
                                      separation / distance, // The coincident-particle branch excludes zero distance.
                                      derivative,
                                      computeAcousticCoefficients(firstParticle, secondParticle)});
            const Real viscosity =
                computeSPHPairViscosity(firstParticle.dynamicViscosity(), secondParticle.dynamicViscosity());
            const Real volumeProduct = advectionVolumes_[firstParticleIndex] * advectionVolumes_[secondParticleIndex];
            const Vec3 viscousForce = computeSPHViscousForce(firstParticle.velocity() - secondParticle.velocity(),
                                                             viscosity,
                                                             derivative,
                                                             distance,
                                                             smoothingLength,
                                                             volumeProduct);
            priorForces_[firstParticleIndex] += viscousForce;
            priorForces_[secondParticleIndex] -= viscousForce;
        }
        if (wallBoundary_ != nullptr)
        {
            std::copy(priorForces_.begin(), priorForces_.end(), fluidPriorForces_.begin());
            wallBoundary_->prepareAdvection(priorForces_, particles_, advectionVolumes_);
        }
        updateCompletedTimeStepLimits();
    }

    void SPHSolverCpu::refreshWallAdvection()
    {
        std::copy(fluidPriorForces_.begin(), fluidPriorForces_.end(), priorForces_.begin());
        wallBoundary_->prepareAdvection(priorForces_, particles_, advectionVolumes_);
    }

    void SPHSolverCpu::updateCompletedTimeStepLimits() noexcept
    {
        TimeStepSignals signals;
        for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex)
        {
            signals.accumulate(particles_.host(particleIndex),
                               priorForces_[particleIndex] + pressureDissipationForces_[particleIndex]);
        }
        computeTimeStepLimits(timeStepLimits_.acousticTimeStep, timeStepLimits_.advectionTimeStep, signals);
    }

    void SPHSolverCpu::advanceAcousticStep(Real timeStep)
    {
        // Like the CK displacement buffer, these drifts leave the advection geometry and volumes fixed.
        advancePressureHalf(timeStep);
        TimeStepLimits nextTimeStepLimits;
        advanceDensityHalf(nextTimeStepLimits, timeStep);
        stageNeighborhood_.rebuildFluid(stageParticles_);
        updateDiagnostics(stageParticles_, stageDensitySummation_, stageNeighborhood_, stagePressureDissipationForces_);

        for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex)
        {
            particles_.host(particleIndex) = stageParticles_.host(particleIndex);
        }
        pressureDissipationForces_.swap(stagePressureDissipationForces_);
        std::swap(neighborhood_, stageNeighborhood_);
        densitySummation_.swap(stageDensitySummation_);
        timeStepLimits_ = nextTimeStepLimits;
        if (wallBoundary_ != nullptr)
        {
            wallBoundary_->acceptStep();
        }
    }

    void SPHSolverCpu::advancePressureHalf(Real timeStep)
    {
        const Real halfTimeStep = 0.5 * timeStep;
        for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex)
        {
            const auto& completedParticle = particles_.host(particleIndex);
            auto& candidateParticle = stageParticles_.host(particleIndex);
            candidateParticle = completedParticle;
            candidateParticle.setDensity(completedParticle.density() + halfTimeStep * completedParticle.densityRate());
            candidateParticle.setPosition(completedParticle.position() + halfTimeStep * completedParticle.velocity());
            updatePressure(candidateParticle);
            candidateParticle.setForce(priorForces_[particleIndex] + pressureDissipationForces_[particleIndex]);
            candidateParticle.setDensityRate(0);
        }

        // As in CK, pressure adds to the dissipative force carried from the preceding density half.
        for (const auto& acousticPair : acousticPairs_)
        {
            auto& firstParticle = stageParticles_.host(acousticPair.firstParticleIndex);
            auto& secondParticle = stageParticles_.host(acousticPair.secondParticleIndex);
            const Real firstParticleVolume = advectionVolumes_[acousticPair.firstParticleIndex];
            const Real secondParticleVolume = advectionVolumes_[acousticPair.secondParticleIndex];
            const Vec3 kernelGradientOnFirst =
                acousticPair.radialKernelDerivative * acousticPair.directionFromSecondToFirst;
            const Real averagePressure =
                acousticPair.acousticCoefficients.averagePressure(firstParticle.pressure(), secondParticle.pressure());
            const Vec3 pressureForceOnFirst =
                (-2 * firstParticleVolume * secondParticleVolume * averagePressure) * kernelGradientOnFirst;
            firstParticle.addForce(pressureForceOnFirst);
            secondParticle.addForce(-pressureForceOnFirst);

            const Real pressureJumpRate =
                acousticPair.radialKernelDerivative * acousticPair.acousticCoefficients.dissipativeVelocityJump(
                                                          firstParticle.pressure() - secondParticle.pressure());
            firstParticle.setDensityRate(firstParticle.densityRate() +
                                         firstParticle.density() * secondParticleVolume * pressureJumpRate);
            secondParticle.setDensityRate(secondParticle.densityRate() -
                                          secondParticle.density() * firstParticleVolume * pressureJumpRate);
        }
        if (wallBoundary_ != nullptr)
        {
            wallBoundary_->addPressureHalf(stageParticles_, priorForces_, advectionVolumes_);
        }
        for (std::size_t particleIndex = 0; particleIndex < stageParticles_.size(); ++particleIndex)
        {
            auto& particle = stageParticles_.host(particleIndex);
            particle.setVelocity(particle.velocity() + (timeStep * particle.inverseMass()) * particle.force());
        }
    }

    void SPHSolverCpu::advanceDensityHalf(TimeStepLimits& nextTimeStepLimits, Real timeStep)
    {
        const Real halfTimeStep = 0.5 * timeStep;
        for (std::size_t particleIndex = 0; particleIndex < stageParticles_.size(); ++particleIndex)
        {
            auto& particle = stageParticles_.host(particleIndex);
            particle.setPosition(particle.position() + halfTimeStep * particle.velocity());
        }

        std::fill(stagePressureDissipationForces_.begin(), stagePressureDissipationForces_.end(), Vec3{});
        for (const auto& acousticPair : acousticPairs_)
        {
            auto& firstParticle = stageParticles_.host(acousticPair.firstParticleIndex);
            auto& secondParticle = stageParticles_.host(acousticPair.secondParticleIndex);
            const Real firstParticleVolume = advectionVolumes_[acousticPair.firstParticleIndex];
            const Real secondParticleVolume = advectionVolumes_[acousticPair.secondParticleIndex];
            const Real firstNormalVelocity = dot(firstParticle.velocity(), acousticPair.directionFromSecondToFirst);
            const Real secondNormalVelocity = dot(secondParticle.velocity(), acousticPair.directionFromSecondToFirst);
            const Real averageNormalVelocity =
                acousticPair.acousticCoefficients.averageNormalVelocity(firstNormalVelocity, secondNormalVelocity);

            const Real firstDivergence = 2 * secondParticleVolume * acousticPair.radialKernelDerivative *
                                         (firstNormalVelocity - averageNormalVelocity);
            const Real secondDivergence = 2 * firstParticleVolume * acousticPair.radialKernelDerivative *
                                          (averageNormalVelocity - secondNormalVelocity);
            firstParticle.setDensityRate(firstParticle.densityRate() + firstParticle.density() * firstDivergence);
            secondParticle.setDensityRate(secondParticle.densityRate() + secondParticle.density() * secondDivergence);

            // CK projects along x_i - x_j. Its positive jump activates damping for separating particles.
            const Real pressureJump =
                acousticPair.acousticCoefficients.dissipativePressureJump(firstNormalVelocity - secondNormalVelocity);
            const Vec3 pressureDissipationForceOnFirst =
                (firstParticleVolume * secondParticleVolume * acousticPair.radialKernelDerivative * pressureJump) *
                acousticPair.directionFromSecondToFirst;
            stagePressureDissipationForces_[acousticPair.firstParticleIndex] += pressureDissipationForceOnFirst;
            stagePressureDissipationForces_[acousticPair.secondParticleIndex] -= pressureDissipationForceOnFirst;
        }
        if (wallBoundary_ != nullptr)
        {
            wallBoundary_->addDensityHalf(stageParticles_, stagePressureDissipationForces_, advectionVolumes_);
        }

        TimeStepSignals signals;
        for (std::size_t particleIndex = 0; particleIndex < stageParticles_.size(); ++particleIndex)
        {
            auto& particle = stageParticles_.host(particleIndex);
            const Real density = particle.density() + halfTimeStep * particle.densityRate();
            // The published density is the divisor for particle volume.
            if (!isFinite(density) || density <= 0)
            {
                throw std::runtime_error("The SPH density half produced a nonpositive or nonfinite density.");
            }
            particle.setDensity(density);
            // Report the endpoint EOS pressure. The next pressure half evaluates its own pressure.
            updatePressure(particle);
            signals.accumulate(particle, priorForces_[particleIndex] + stagePressureDissipationForces_[particleIndex]);
        }
        computeTimeStepLimits(nextTimeStepLimits.acousticTimeStep, nextTimeStepLimits.advectionTimeStep, signals);
    }

    void SPHSolverCpu::updateDiagnostics(SPHParticleStorage& particles,
                                         std::vector<Real>& densitySummation,
                                         const SPHNeighborhood& neighborhood,
                                         const std::vector<Vec3>& carriedDissipation) const
    {
        // Public forces and gradient sums describe the published positions. The acoustic halves use their
        // own fixed advection stencil and a separate carried force.
        for (std::size_t particleIndex = 0; particleIndex < particles.size(); ++particleIndex)
        {
            auto& particle = particles.host(particleIndex);
            particle.setForce(priorForces_[particleIndex] + carriedDissipation[particleIndex]);
            particle.setKernelGradientSum({});
        }
        for (const auto& [firstParticleIndex, secondParticleIndex] : neighborhood.pairs())
        {
            auto& firstParticle = particles.host(firstParticleIndex);
            auto& secondParticle = particles.host(secondParticleIndex);
            const Vec3 separation = firstParticle.position() - secondParticle.position();
            const Real distance = computeSeparationLength(separation);
            if (distance == 0)
            {
                continue;
            }

            const Real smoothingLength =
                computeSPHPairSmoothingLength(firstParticle.smoothingLength(), secondParticle.smoothingLength());
            // The coincident-particle branch excludes zero distance.
            const Vec3 kernelGradientOnFirst =
                computeSPHKernelDerivative(distance, smoothingLength) * (separation / distance);
            // SPHParticle::isValid and advanceDensityHalf guarantee a positive current density.
            const Real firstParticleVolume = firstParticle.mass() / firstParticle.density();
            const Real secondParticleVolume = secondParticle.mass() / secondParticle.density();
            const Real averagePressure = computeAcousticCoefficients(firstParticle, secondParticle)
                                             .averagePressure(firstParticle.pressure(), secondParticle.pressure());
            const Vec3 pressureForceOnFirst =
                (-2 * firstParticleVolume * secondParticleVolume * averagePressure) * kernelGradientOnFirst;
            firstParticle.addForce(pressureForceOnFirst);
            secondParticle.addForce(-pressureForceOnFirst);
            firstParticle.setKernelGradientSum(firstParticle.kernelGradientSum() +
                                               secondParticleVolume * kernelGradientOnFirst);
            secondParticle.setKernelGradientSum(secondParticle.kernelGradientSum() -
                                                firstParticleVolume * kernelGradientOnFirst);
        }

        densitySummation.resize(particles.size());
        for (std::size_t particleIndex = 0; particleIndex < particles.size(); ++particleIndex)
        {
            auto& particle = particles.host(particleIndex);
            Real totalWeight = particle.referenceVolume() * computeSPHKernelValue(0, particle.smoothingLength());
            // SPHParticleStorage::add verifies positive reference densities through SPHParticle::isValid.
            Real compressionSum = totalWeight * (particle.density() / particle.referenceDensity());
            for (const std::size_t neighborParticleIndex : neighborhood.neighbors(particleIndex))
            {
                const auto& neighbor = particles.host(neighborParticleIndex);
                const Real smoothingLength =
                    computeSPHPairSmoothingLength(particle.smoothingLength(), neighbor.smoothingLength());
                const Real distance = computeSeparationLength(neighbor.position() - particle.position());
                const Real weight = neighbor.referenceVolume() * computeSPHKernelValue(distance, smoothingLength);
                totalWeight += weight;
                compressionSum += weight * (neighbor.density() / neighbor.referenceDensity());
            }
            if (wallBoundary_ != nullptr)
            {
                wallBoundary_->addDiagnostics(totalWeight, compressionSum, particle, priorForces_[particleIndex]);
            }
            // initialize verifies the positive self weight. Neighboring kernel weights are nonnegative.
            densitySummation[particleIndex] = particle.referenceDensity() * (compressionSum / totalWeight);
            if (!isFinite(densitySummation[particleIndex]) || !isFinite(particle.pressure()) ||
                !isFinite(particle.force()) || !isFinite(particle.densityRate()) ||
                !isFinite(particle.kernelGradientSum()))
            {
                throw std::runtime_error("An SPH integration stage produced nonfinite diagnostics.");
            }
        }
    }
} // namespace fundem
