/// @file SPHSolverCpu.cpp
#include "SPHSolver.h"

#include "execution/cpu/SPHWallBoundaryCpu.h"
#include "execution/sharedCore/sphFluidFunction.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace fundem
{
    namespace
    {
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

    void SPHSolver::setWallBoundary(SPHWallBoundaryCpu& boundary)
    {
        requireConfiguration();
        wallBoundary_ = &boundary;
    }

    void SPHSolver::detachWallBoundary(const SPHWallBoundaryCpu& boundary) noexcept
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

    void SPHSolver::evaluateWallLoads(std::vector<Vec3>& forces, std::vector<Vec3>& torques) const
    {
        if (wallBoundary_ == nullptr)
        {
            forces.clear();
            torques.clear();
            return;
        }
        wallBoundary_->evaluateEndpointLoads(forces, torques, particles_, fluidPriorForces_);
    }

    void SPHSolver::initializeCpu()
    {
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
        prepareAdvectionCpu();
        updateDiagnosticsCpu(particles_, densitySummation_, neighborhood_, pressureDissipationForces_);
    }

    void SPHSolver::prepareAcousticStepCpu(bool isAdvectionIntervalComplete)
    {
        if (isAdvectionIntervalComplete)
        {
            prepareAdvectionCpu();
        }
        else if (wallBoundary_ != nullptr && wallBoundary_->requiresAdvectionRefresh())
        {
            std::copy(fluidPriorForces_.begin(), fluidPriorForces_.end(), priorForces_.begin());
            wallBoundary_->prepareAdvection(priorForces_, particles_, advectionVolumes_);
            updateCompletedTimeStepLimitsCpu();
        }
    }

    void SPHSolver::prepareAdvectionCpu()
    {
        // Reserve before replacing the held forces or stencil.
        acousticPairs_.reserve(neighborhood_.pairs().size());
        for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex)
        {
            const auto& particle = particles_.host(particleIndex);
            // SPHParticle::isValid and advanceDensityHalfCpu guarantee a positive completed density.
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
        updateCompletedTimeStepLimitsCpu();
    }

    void SPHSolver::updateCompletedTimeStepLimitsCpu() noexcept
    {
        TimeStepSignals signals;
        for (std::size_t particleIndex = 0; particleIndex < particles_.size(); ++particleIndex)
        {
            signals.accumulate(particles_.host(particleIndex),
                               priorForces_[particleIndex] + pressureDissipationForces_[particleIndex]);
        }
        computeTimeStepLimits(timeStepLimits_.acousticTimeStep, timeStepLimits_.advectionTimeStep, signals);
    }

    void SPHSolver::publishAcousticStepCpu(const TimeStepLimits& nextTimeStepLimits)
    {
        stageNeighborhood_.rebuildFluid(stageParticles_);
        updateDiagnosticsCpu(
            stageParticles_, stageDensitySummation_, stageNeighborhood_, stagePressureDissipationForces_);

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

    void SPHSolver::advancePressureHalfCpu(Real timeStep)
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

    void SPHSolver::advanceDensityHalfCpu(TimeStepLimits& nextTimeStepLimits, Real timeStep)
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

    void SPHSolver::updateDiagnosticsCpu(SPHParticleStorage& particles,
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
            // SPHParticle::isValid and advanceDensityHalfCpu guarantee a positive current density.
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
