/// @file DEMSolver.cpp
#include "DEMSolver.h"

#if FUNDEMGAMMA_HAS_CUDA
#include "data/CudaStatus.h"
#include <cuda_runtime_api.h>
#endif
#include "execution/sharedCore/periodicBoundary.h"
#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
#include "data/ParaViewOutput.h"
#include "data/FastStart.h"

#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <system_error>
#include <utility>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fundem
{
    namespace
    {
        constexpr const char* k_axisNames[] = {"X", "Y", "Z"};
        constexpr Real k_levelSetParticleVerletDiameterFraction = 0.05;

#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
        constexpr const char* k_fastStartFileName = "restart.fstart";

        bool containsInputPath(const std::filesystem::path& entry, const std::filesystem::path& input)
        {
            const auto relative = input.lexically_relative(entry);
            return !relative.empty() && *relative.begin() != "..";
        }
#endif

        /// Computes periodic search reaches from eligible, distinct pairs in the current model [m].
        /// Mobile level sets are ordered by surface radius, with input order breaking ties.
        void computePeriodicPairSearchReaches(
            Real& sphereSpherePairReach,
            Real& sphereLevelSetPairReach,
            Real& levelSetLevelSetPairReach,
            const SphereStorage& spheres,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries)
        {
            Real largestMobileSphereRadius = 0;
            Real largestFixedSphereRadius = 0;
            for (std::size_t sphereIndex = 0; sphereIndex < spheres.size(); ++sphereIndex)
            {
                const auto& sphere = spheres.host(sphereIndex);
                if (sphere.inverseMass() == 0)
                {
                    largestFixedSphereRadius = std::max(largestFixedSphereRadius, sphere.radius());
                    continue;
                }
                // Compare with previous rows before admitting this sphere as a possible partner.
                if (largestMobileSphereRadius > 0)
                {
                    sphereSpherePairReach =
                        std::max(sphereSpherePairReach, largestMobileSphereRadius + sphere.radius());
                }
                largestMobileSphereRadius = std::max(largestMobileSphereRadius, sphere.radius());
            }
            if (largestMobileSphereRadius > 0 && largestFixedSphereRadius > 0)
            {
                sphereSpherePairReach =
                    std::max(sphereSpherePairReach, largestMobileSphereRadius + largestFixedSphereRadius);
            }

            const Real largestSphereRadius = std::max(largestMobileSphereRadius, largestFixedSphereRadius);
            Real largestFixedLevelSetSearchRadius = 0;
            std::vector<const LevelSetGeometry*> mobileGeometries;
            mobileGeometries.reserve(levelSetParticles.size());
            for (std::size_t particleIndex = 0; particleIndex < levelSetParticles.size(); ++particleIndex)
            {
                const auto& particle = levelSetParticles.host(particleIndex);
                const auto& geometry = geometries.geometry(particle.geometryIndex());
                if (particle.inverseMass() == 0)
                {
                    largestFixedLevelSetSearchRadius =
                        std::max(largestFixedLevelSetSearchRadius, geometry.searchBoundingRadius());
                }
                else
                {
                    mobileGeometries.push_back(&geometry);
                    if (largestSphereRadius > 0)
                    {
                        sphereLevelSetPairReach =
                            std::max(sphereLevelSetPairReach, largestSphereRadius + geometry.searchBoundingRadius());
                    }
                }
            }
            if (largestMobileSphereRadius > 0 && largestFixedLevelSetSearchRadius > 0)
            {
                sphereLevelSetPairReach =
                    std::max(sphereLevelSetPairReach, largestMobileSphereRadius + largestFixedLevelSetSearchRadius);
            }
            std::stable_sort(mobileGeometries.begin(), mobileGeometries.end(),
                [](const LevelSetGeometry* first, const LevelSetGeometry* second)
                {
                    return first->boundingRadius() < second->boundingRadius();
                });
            // For each mobile slave, the preceding owner has the largest eligible master radius.
            for (std::size_t slaveRow = 1; slaveRow < mobileGeometries.size(); ++slaveRow)
            {
                levelSetLevelSetPairReach = std::max(
                    levelSetLevelSetPairReach,
                    mobileGeometries[slaveRow - 1]->boundingRadius() +
                        mobileGeometries[slaveRow]->searchBoundingRadius());
            }
            if (!mobileGeometries.empty() && largestFixedLevelSetSearchRadius > 0)
            {
                levelSetLevelSetPairReach =
                    std::max(levelSetLevelSetPairReach,
                             mobileGeometries.back()->boundingRadius() + largestFixedLevelSetSearchRadius);
            }
        }
    } // namespace

    std::size_t DEMSolver::add(const ParticleMaterial& particleMaterial)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        return particleMaterials_.add(particleMaterial);
    }

    std::size_t DEMSolver::add(const BondMaterial& bondMaterial)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        return bondMaterials_.add(bondMaterial);
    }

    std::size_t DEMSolver::add(const LinearContactMaterial& contactMaterial)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        // Contact materials can be bound against a different material table before insertion.
        (void)particleMaterials_.host(static_cast<std::size_t>(contactMaterial.firstParticleMaterialIndex()));
        (void)particleMaterials_.host(static_cast<std::size_t>(contactMaterial.secondParticleMaterialIndex()));
        return linearContactMaterials_.add(contactMaterial);
    }

    std::size_t DEMSolver::add(const LevelSetContactMaterial& contactMaterial)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        (void)particleMaterials_.host(static_cast<std::size_t>(contactMaterial.firstParticleMaterialIndex()));
        (void)particleMaterials_.host(static_cast<std::size_t>(contactMaterial.secondParticleMaterialIndex()));
        return levelSetContactMaterials_.add(contactMaterial);
    }

    int DEMSolver::add(const GeometryInput& geometry)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        return geometries_.add(geometry);
    }

    std::size_t DEMSolver::add(const Sphere& sphere)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        (void)particleMaterials_.host(static_cast<std::size_t>(sphere.particleMaterialIndex()));
        return spheres_.add(sphere);
    }

    std::size_t DEMSolver::add(const LevelSetParticle& particle)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        (void)particleMaterials_.host(static_cast<std::size_t>(particle.particleMaterialIndex()));
        (void)geometries_.geometry(static_cast<std::size_t>(particle.geometryIndex()));
        return levelSetParticles_.add(particle);
    }

    std::size_t DEMSolver::add(const Bond& bond)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        const auto masterParticleIndex = static_cast<std::size_t>(bond.masterParticleIndex());
        const auto slaveParticleIndex = static_cast<std::size_t>(bond.slaveParticleIndex());
        BondStorage* bonds = nullptr;
        switch (bond.pairType())
        {
        case Bond::PairType::SphereSphere:
            (void)spheres_.host(masterParticleIndex);
            (void)spheres_.host(slaveParticleIndex);
            bonds = &sphereSphereInteractions_.bonds();
            break;
        case Bond::PairType::SphereLevelSet:
            (void)spheres_.host(masterParticleIndex);
            (void)levelSetParticles_.host(slaveParticleIndex);
            bonds = &sphereLevelSetInteractions_.bonds();
            break;
        case Bond::PairType::LevelSetLevelSet:
            (void)levelSetParticles_.host(masterParticleIndex);
            (void)levelSetParticles_.host(slaveParticleIndex);
            bonds = &levelSetLevelSetInteractions_.bonds();
            break;
        default:
            throw std::invalid_argument("Cannot add a bond without an assigned particle pair.");
        }

        const auto& bondMaterial = bondMaterials_.host(static_cast<std::size_t>(bond.bondMaterialIndex()));
        if (bondMaterial.isFractureEnabled() && !(bond.crossSectionArea() > 0))
        {
            throw std::invalid_argument("A bond with fracture enabled requires a positive cross-sectional area.");
        }
        return bonds->add(bond);
    }

    void DEMSolver::addSteps(std::size_t stepCount)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("DEMSolver settings are locked until finalize().");
        }
        if (stepCount > std::numeric_limits<std::size_t>::max() - stepIndex_)
        {
            throw std::overflow_error("The requested stopping step exceeds the supported step count.");
        }
        totalSteps_ = stepIndex_ + stepCount;
    }

    void DEMSolver::setExecutionCpu(int cpuThreadCount)
    {
        if (hasInitialized_)
        {
            throw std::logic_error("Execution settings are locked during and after successful initialization.");
        }
        if (cpuThreadCount <= 0)
        {
            throw std::invalid_argument("The CPU thread count must be positive.");
        }
#ifdef _OPENMP
        omp_set_num_threads(cpuThreadCount);
#endif
        executionMode_ = DEMExecutionMode::Cpu;
    }

    void DEMSolver::setExecutionGpu(int gpuDeviceId)
    {
#if FUNDEMGAMMA_HAS_CUDA
        if (hasInitialized_)
        {
            throw std::logic_error("Execution settings are locked during and after successful initialization.");
        }
        if (gpuDeviceId < 0)
        {
            throw std::out_of_range("GPU device ID must be nonnegative.");
        }
        int gpuDeviceCount = 0;
        throwOnCudaError(cudaGetDeviceCount(&gpuDeviceCount));
        if (gpuDeviceId >= gpuDeviceCount)
        {
            throw std::out_of_range("GPU device ID is outside the visible device range.");
        }
        throwOnCudaError(cudaSetDevice(gpuDeviceId));
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
        executionMode_ = DEMExecutionMode::Gpu;
#else
        (void)gpuDeviceId;
        throw std::logic_error("GPU execution requires a FunDEMGamma build with CUDA support.");
#endif
    }

    void DEMSolver::setExecutionHybrid(int cpuThreadCount, int gpuDeviceId)
    {
#if FUNDEMGAMMA_HAS_CUDA
        if (hasInitialized_)
        {
            throw std::logic_error("Execution settings are locked during and after successful initialization.");
        }
        if (cpuThreadCount <= 0)
        {
            throw std::invalid_argument("The CPU thread count must be positive.");
        }
        if (gpuDeviceId < 0)
        {
            throw std::out_of_range("GPU device ID must be nonnegative.");
        }
        int gpuDeviceCount = 0;
        throwOnCudaError(cudaGetDeviceCount(&gpuDeviceCount));
        if (gpuDeviceId >= gpuDeviceCount)
        {
            throw std::out_of_range("GPU device ID is outside the visible device range.");
        }
        throwOnCudaError(cudaSetDevice(gpuDeviceId));
#ifdef _OPENMP
        omp_set_num_threads(cpuThreadCount);
#endif
        executionMode_ = DEMExecutionMode::Hybrid;
#else
        (void)cpuThreadCount;
        (void)gpuDeviceId;
        throw std::logic_error("Hybrid execution requires a FunDEMGamma build with CUDA support.");
#endif
    }

    void DEMSolver::setDomain(const Vec3& minimumBoundary, const Vec3& maximumBoundary)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("DEMSolver settings are locked until finalize().");
        }
        if (!isFinite(minimumBoundary) || !isFinite(maximumBoundary) ||
            minimumBoundary.x > maximumBoundary.x || minimumBoundary.y > maximumBoundary.y ||
            minimumBoundary.z > maximumBoundary.z)
        {
            throw std::invalid_argument("Domain bounds must be finite and ordered on every axis.");
        }
        if (hasInitialized_ &&
            (minimumBoundary_ != minimumBoundary || maximumBoundary_ != maximumBoundary))
        {
            throw std::logic_error("Domain bounds are fixed after the first successful initialization.");
        }
        if (!fastStartInputPath_.empty())
        {
            for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
            {
                if (periodicAxes_[axis] &&
                    (minimumBoundary_[axis] != minimumBoundary[axis] ||
                        maximumBoundary_[axis] != maximumBoundary[axis]))
                {
                    throw std::logic_error("The restored bounds on periodic axes are fixed.");
                }
            }
        }
        minimumBoundary_ = minimumBoundary;
        maximumBoundary_ = maximumBoundary;
    }

    void DEMSolver::setPeriodicAxes(bool periodicX, bool periodicY, bool periodicZ)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("DEMSolver settings are locked until finalize().");
        }
        const FixedArray<bool, 3> periodicAxes{periodicX, periodicY, periodicZ};
        if (periodicAxes_ == periodicAxes)
        {
            return;
        }
        if (hasInitialized_ || !fastStartInputPath_.empty())
        {
            throw std::logic_error("Periodic axes are fixed after initialization or checkpoint restore.");
        }
        periodicAxes_ = periodicAxes;
    }

    void DEMSolver::setTimeStep(Real timeStep)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("DEMSolver settings are locked until finalize().");
        }
        if (!isFinite(timeStep) || timeStep <= 0)
        {
            throw std::invalid_argument("The time step must be positive and finite.");
        }
        timeStep_ = timeStep;
    }

    void DEMSolver::setSphereSphereVerletSkin(Real particleVerletSkin)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("DEMSolver settings are locked until finalize().");
        }
        if (!isFiniteNonnegative(particleVerletSkin))
        {
            throw std::invalid_argument("The sphere-sphere Verlet skin must be nonnegative and finite.");
        }
        sphereSphereVerletSkin_ = particleVerletSkin;
        sphereSphereVerletNeighbors_.invalidateNeighbors();
    }

    void DEMSolver::setSphereLevelSetVerletSkin(Real particleVerletSkin)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("DEMSolver settings are locked until finalize().");
        }
        if (!isFiniteNonnegative(particleVerletSkin))
        {
            throw std::invalid_argument("The sphere-level-set Verlet skin must be nonnegative and finite.");
        }
        sphereLevelSetVerletSkin_ = particleVerletSkin;
        sphereLevelSetVerletNeighbors_.invalidateNeighbors();
    }

    void DEMSolver::setLevelSetParticleVerletSkin(Real particleVerletSkin, Real surfaceNodeVerletSkin)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("DEMSolver settings are locked until finalize().");
        }
        if (!isFiniteNonnegative(particleVerletSkin) || !isFiniteNonnegative(surfaceNodeVerletSkin))
        {
            throw std::invalid_argument("LevelSetParticle Verlet skins must be nonnegative and finite.");
        }
        if (particleVerletSkin == 0 && surfaceNodeVerletSkin > 0)
        {
            throw std::invalid_argument("A LevelSetParticle surface-node skin requires a positive particle skin.");
        }
        levelSetParticleVerletSkin_ = particleVerletSkin;
        surfaceNodeVerletSkin_ = surfaceNodeVerletSkin;
        hasExplicitLevelSetParticleVerletSkin_ = true;
        levelSetLevelSetInteractions_.invalidateParticleNeighborCache();
    }

    void DEMSolver::setGravity(const Vec3& gravity)
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("DEMSolver settings are locked until finalize().");
        }
        if (!isFinite(gravity))
        {
            throw std::invalid_argument("Gravity must be finite.");
        }
        gravity_ = gravity;
    }

    void DEMSolver::setOutputDirectory(const std::string& directory)
    {
        if (hasInitialized_)
        {
            throw std::logic_error("Output settings are locked during and after successful initialization.");
        }
        if (directory.empty())
        {
            throw std::invalid_argument("The output directory must contain a path.");
        }
        outputDirectory_ = directory;
    }

    void DEMSolver::setAnimationOutputIntervalSteps(std::size_t intervalSteps)
    {
        if (hasInitialized_)
        {
            throw std::logic_error("Output settings are locked during and after successful initialization.");
        }
        if (intervalSteps == 0)
        {
            throw std::invalid_argument("The animation output interval must be positive.");
        }
        animationOutputIntervalSteps_ = intervalSteps;
    }

    void DEMSolver::setAnimationOutputFields(const AnimationOutputFields& extraFields)
    {
        if (hasInitialized_)
        {
            throw std::logic_error("Output settings are locked during and after successful initialization.");
        }
        animationOutputFields_ = AnimationOutputFields{extraFields};
    }

    Real DEMSolver::computeMaximumSphereRadius() const
    {
        Real maximumSphereRadius = 0;
        for (std::size_t sphereIndex = 0; sphereIndex < spheres_.size(); ++sphereIndex)
        {
            maximumSphereRadius = std::max(maximumSphereRadius, spheres_.host(sphereIndex).radius());
        }
        return maximumSphereRadius;
    }

    void DEMSolver::validateSphereRadiiAgainstSdfGridBoundaries(Real maximumSphereRadius) const
    {
        if (maximumSphereRadius == 0)
        {
            return;
        }

        for (std::size_t geometryIndex = 0; geometryIndex < geometries_.size(); ++geometryIndex)
        {
            const auto& sdfGridNodeCountsPerAxis = geometries_.geometry(geometryIndex).gridNodeCountsPerAxis();
            const auto* signedDistances = geometries_.signedDistanceData(geometryIndex);
            const int sdfRowStride = sdfGridNodeCountsPerAxis[0];
            const int sdfPlaneStride = sdfRowStride * sdfGridNodeCountsPerAxis[1];
            const int lastSdfNodeX = sdfGridNodeCountsPerAxis[0] - 1;
            const int lastSdfNodeY = sdfGridNodeCountsPerAxis[1] - 1;
            const int lastSdfNodeZ = sdfGridNodeCountsPerAxis[2] - 1;
            Real minimumPositiveBoundaryDistance = std::numeric_limits<Real>::infinity();
            const auto includeSdfBoundarySample = [&](int sdfNodeIndex)
            {
                const Real boundarySignedDistance = signedDistances[sdfNodeIndex];
                if (boundarySignedDistance > 0)
                {
                    minimumPositiveBoundaryDistance = std::min(minimumPositiveBoundaryDistance, boundarySignedDistance);
                }
            };

            for (int z = 0; z <= lastSdfNodeZ; ++z)
            {
                for (int y = 0; y <= lastSdfNodeY; ++y)
                {
                    const int firstSdfNodeIndex = z * sdfPlaneStride + y * sdfRowStride;
                    if (z == 0 || z == lastSdfNodeZ || y == 0 || y == lastSdfNodeY)
                    {
                        for (int x = 0; x <= lastSdfNodeX; ++x)
                        {
                            includeSdfBoundarySample(firstSdfNodeIndex + x);
                        }
                    }
                    else
                    {
                        includeSdfBoundarySample(firstSdfNodeIndex);
                        includeSdfBoundarySample(firstSdfNodeIndex + lastSdfNodeX);
                    }
                }
            }

            if (maximumSphereRadius >= minimumPositiveBoundaryDistance)
            {
                throw std::invalid_argument(
                    "Maximum sphere radius must be less than every positive grid boundary signed distance for "
                    "level-set geometry " + std::to_string(geometryIndex) + " (radius " +
                    std::to_string(maximumSphereRadius) + " m, minimum positive boundary distance " +
                    std::to_string(minimumPositiveBoundaryDistance) + " m).");
            }
        }
    }

    void DEMSolver::validatePeriodicDomainLengths() const
    {
        if (!hasPeriodicAxes(periodicAxes_))
        {
            return;
        }
        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
        {
            if (periodicAxes_[axis] && (!isFinite(domainLength[axis]) || domainLength[axis] <= 0))
            {
                throw std::invalid_argument(
                    std::string("Periodic domain length must be positive and finite on axis ") +
                    k_axisNames[axis]);
            }
        }
    }

    void DEMSolver::initializeLevelSetParticleVerletSkin(Real levelSetLevelSetPairReach)
    {
        if (hasExplicitLevelSetParticleVerletSkin_)
        {
            return;
        }

        levelSetParticleVerletSkin_ = 0;
        surfaceNodeVerletSkin_ = 0;
        if (!hasEligibleLevelSetLevelSetPairs_)
        {
            return;
        }

        const Real infinity = std::numeric_limits<Real>::infinity();
        Real minimumSolidVolume = infinity;
        Real minimumFallbackRadius = infinity;
        Real firstLevelSetOwnerRadius = infinity;
        std::size_t firstLevelSetOwnerIndex = levelSetParticles_.size();
        for (std::size_t particleIndex = 0; particleIndex < levelSetParticles_.size(); ++particleIndex)
        {
            const auto& particle = levelSetParticles_.host(particleIndex);
            if (particle.inverseMass() == 0)
            {
                continue;
            }

            const auto& geometry = geometries_.geometry(particle.geometryIndex());
            const Real solidVolume = geometry.volume();
            const Real surfaceBoundingRadius = geometry.boundingRadius();
            if (solidVolume > 0)
            {
                minimumSolidVolume = std::min(minimumSolidVolume, solidVolume);
            }
            else
            {
                minimumFallbackRadius = std::min(minimumFallbackRadius, surfaceBoundingRadius);
            }

            if (surfaceBoundingRadius < firstLevelSetOwnerRadius)
            {
                firstLevelSetOwnerRadius = surfaceBoundingRadius;
                firstLevelSetOwnerIndex = particleIndex;
            }
        }

        // The positive constant pi gives the diameter of a sphere with the same volume.
        const Real minimumParticleDiameter =
            std::min(std::cbrt(minimumSolidVolume) * std::cbrt(6 / k_pi), 2 * minimumFallbackRadius);
        Real particleVerletSkin = k_levelSetParticleVerletDiameterFraction * minimumParticleDiameter;
        for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
        {
            if (!periodicAxes_[axis])
            {
                continue;
            }

            const Real halfPeriod = 0.5 * (maximumBoundary_[axis] - minimumBoundary_[axis]);
            if (levelSetLevelSetPairReach + particleVerletSkin >= halfPeriod)
            {
                const Real maximumReach = std::nextafter(halfPeriod, Real{0});
                particleVerletSkin = std::max(Real{0}, maximumReach - levelSetLevelSetPairReach);
                // Recheck the same rounded sum used by the periodic reach validation.
                if (levelSetLevelSetPairReach + particleVerletSkin >= halfPeriod)
                {
                    particleVerletSkin = 0;
                }
            }
        }
        if (particleVerletSkin == 0)
        {
            return;
        }

        // The smallest mobile owner (first by index on a tie) is the only particle that
        // cannot be a query target. Its geometry can still be shared by other particles.
        Real minimumSdfGridSpacing = infinity;
        for (std::size_t particleIndex = 0; particleIndex < levelSetParticles_.size(); ++particleIndex)
        {
            if (particleIndex != firstLevelSetOwnerIndex)
            {
                const auto& particle = levelSetParticles_.host(particleIndex);
                minimumSdfGridSpacing = std::min(
                    minimumSdfGridSpacing, geometries_.geometry(particle.geometryIndex()).gridSpacing());
            }
        }

        levelSetParticleVerletSkin_ = particleVerletSkin;
        surfaceNodeVerletSkin_ = 0.5 * std::min(particleVerletSkin, minimumSdfGridSpacing);
    }

    void DEMSolver::validatePeriodicContactSearchReach(
        Real sphereSpherePairReach, Real sphereLevelSetPairReach, Real levelSetLevelSetPairReach) const
    {
        if (!hasPeriodicAxes(periodicAxes_))
        {
            return;
        }

        const Vec3 periodLengths = maximumBoundary_ - minimumBoundary_;
        // Each list uses independent reference positions. Unused skins impose no restriction.
        const Real maximumContactSearchReach = std::max({
            hasEligibleSphereSpherePairs_ ? sphereSpherePairReach + sphereSphereVerletSkin_ : 0,
            hasEligibleSphereLevelSetPairs_ ? sphereLevelSetPairReach + sphereLevelSetVerletSkin_ : 0,
            hasEligibleLevelSetLevelSetPairs_ ? levelSetLevelSetPairReach +
                std::max(levelSetParticleVerletSkin_, surfaceNodeVerletSkin_) : 0});
        for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
        {
            if (periodicAxes_[axis] && maximumContactSearchReach >= 0.5 * periodLengths[axis])
            {
                throw std::invalid_argument(
                    std::string("Contact search reach must be less than half the period on axis ") +
                    k_axisNames[axis]);
            }
        }
    }

    void DEMSolver::initialize()
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("DEMSolver::initialize() requires DEMSolverState::Configurating.");
        }
        const bool isFirstInitialization = !hasInitialized_;
        hasInitialized_ = true;

        try
        {
            const Real maximumSphereRadius = geometries_.size() == 0 ? 0 : computeMaximumSphereRadius();
            validateSphereRadiiAgainstSdfGridBoundaries(maximumSphereRadius);
            geometries_.buildSphereContactEnvelopes(maximumSphereRadius);
            validatePeriodicDomainLengths();
            linearContactMaterials_.ensureParticleMaterialCount(particleMaterials_.size());
            levelSetContactMaterials_.ensureParticleMaterialCount(particleMaterials_.size());
            sphereSpatialGrid_.build(spheres_, minimumBoundary_, maximumBoundary_);
            levelSetParticleSpatialGrid_.build(levelSetParticles_, geometries_, minimumBoundary_, maximumBoundary_);
            // Mobile levels precede the fixed level. An empty grid still has a placeholder level.
            const bool hasMobileSpheres =
                spheres_.size() != 0 && !sphereSpatialGrid_.gridLevel(0).isFixedParticleGridLevel_;
            const bool hasMobileLevelSets = levelSetParticles_.size() != 0 &&
                !levelSetParticleSpatialGrid_.gridLevel(0).isFixedParticleGridLevel_;
            hasEligibleSphereSpherePairs_ = hasMobileSpheres && spheres_.size() > 1;
            hasEligibleSphereLevelSetPairs_ = (hasMobileSpheres && levelSetParticles_.size() != 0) ||
                (hasMobileLevelSets && spheres_.size() != 0);
            hasEligibleLevelSetLevelSetPairs_ = hasMobileLevelSets && levelSetParticles_.size() > 1;

            Real sphereSpherePairReach = 0;
            Real sphereLevelSetPairReach = 0;
            Real levelSetLevelSetPairReach = 0;
            if (hasPeriodicAxes(periodicAxes_))
            {
                computePeriodicPairSearchReaches(sphereSpherePairReach,
                                                 sphereLevelSetPairReach,
                                                 levelSetLevelSetPairReach,
                                                 spheres_,
                                                 levelSetParticles_,
                                                 geometries_);
            }
            initializeLevelSetParticleVerletSkin(levelSetLevelSetPairReach);
            validatePeriodicContactSearchReach(
                sphereSpherePairReach, sphereLevelSetPairReach, levelSetLevelSetPairReach);

            sphereSphereInteractions_.build(spheres_);
            sphereLevelSetInteractions_.build(spheres_);
            levelSetLevelSetInteractions_.build(levelSetParticles_, geometries_);
            sphereSphereVerletNeighbors_.reset(
                hasEligibleSphereSpherePairs_ && sphereSphereVerletSkin_ > 0 ? spheres_.size() : 0);
            const bool cacheMixedPairs = hasEligibleSphereLevelSetPairs_ && sphereLevelSetVerletSkin_ > 0;
            sphereLevelSetVerletNeighbors_.reset(
                cacheMixedPairs ? spheres_.size() : 0, cacheMixedPairs ? levelSetParticles_.size() : 0);

#if FUNDEMGAMMA_HAS_CUDA
            const cudaStream_t stream = cudaStreamPerThread;
            switch (executionMode_)
            {
            case DEMExecutionMode::Cpu:
                break;
            case DEMExecutionMode::Gpu:
                particleMaterials_.upload(stream);
                linearContactMaterials_.upload(stream);
                bondMaterials_.upload(stream);
                geometries_.upload(stream);
                spheres_.upload(stream);
                levelSetParticles_.upload(stream);
                sphereSpatialGrid_.upload(stream);
                sphereSphereInteractions_.upload(stream);
                if (hasEligibleSphereSpherePairs_ && sphereSphereVerletSkin_ > 0)
                {
                    sphereSphereVerletNeighbors_.upload(stream);
                }
                sphereLevelSetInteractions_.upload(stream);
                if (cacheMixedPairs)
                {
                    sphereLevelSetVerletNeighbors_.upload(stream);
                }
                levelSetContactMaterials_.upload(stream);
                levelSetParticleSpatialGrid_.upload(stream);
                levelSetLevelSetInteractions_.upload(stream);
                break;
            case DEMExecutionMode::Hybrid:
                particleMaterials_.upload(stream);
                linearContactMaterials_.upload(stream);
                bondMaterials_.upload(stream);
                geometries_.upload(stream);
                spheres_.upload(stream);
                levelSetParticles_.upload(stream);
                sphereSpatialGrid_.upload(stream);
                sphereSphereInteractions_.upload(stream);
                if (hasEligibleSphereSpherePairs_ && sphereSphereVerletSkin_ > 0)
                {
                    sphereSphereVerletNeighbors_.upload(stream);
                }
                sphereLevelSetInteractions_.upload(stream);
                if (cacheMixedPairs)
                {
                    sphereLevelSetVerletNeighbors_.upload(stream);
                }
                break;
            }
#endif

#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
            const std::filesystem::path outputDirectory(outputDirectory_);
            if (isFirstInitialization)
            {
                const auto resolvedOutputDirectory = std::filesystem::weakly_canonical(
                    std::filesystem::absolute(outputDirectory));
                if (resolvedOutputDirectory == resolvedOutputDirectory.root_path())
                {
                    throw std::invalid_argument("The solver output directory must be below the filesystem root.");
                }
                std::filesystem::create_directories(outputDirectory);
                const auto publishedExtension =
                    findFastStartExtensionPath(resolvedOutputDirectory / k_fastStartFileName);
                for (const auto& entry : std::filesystem::directory_iterator(outputDirectory))
                {
                    const auto entryPath = std::filesystem::weakly_canonical(entry.path());
                    const bool containsInput = containsInputPath(entryPath, fastStartInputPath_) ||
                                               containsInputPath(entryPath, fastStartInputExtensionPath_);
                    if (entry.path().filename() != k_fastStartFileName &&
                        entryPath != publishedExtension && !containsInput)
                    {
                        std::filesystem::remove_all(entry.path());
                    }
                }
            }

            writeGeometryLibrary(outputDirectory / "animation" / "geometry.vtkhdf", geometries_);
#endif
            state_ = DEMSolverState::Stepping;
            initializeParticleLoads();
        }
        catch (...)
        {
#if FUNDEMGAMMA_HAS_CUDA
            const bool initialSearchStarted = state_ == DEMSolverState::Stepping;
#endif
            hasInitialized_ = !isFirstInitialization;
            state_ = DEMSolverState::Configurating;
#if FUNDEMGAMMA_HAS_CUDA
            if (initialSearchStarted && executionMode_ != DEMExecutionMode::Cpu)
            {
                // The failed search may have changed device offsets. Restore only the tables checked
                // before the next full upload. Host contacts and history remain the committed snapshot.
                const cudaStream_t stream = cudaStreamPerThread;
                sphereSphereInteractions_.contactRanges().upload(stream);
                sphereSphereInteractions_.contactHistoryRanges().upload(stream);
                sphereLevelSetInteractions_.contactRanges().upload(stream);
                sphereLevelSetInteractions_.contactHistoryRanges().upload(stream);
                if (executionMode_ == DEMExecutionMode::Gpu)
                {
                    levelSetLevelSetInteractions_.particleNeighborRanges().upload(stream);
                    levelSetLevelSetInteractions_.nodeContactRanges().upload(stream);
                    levelSetLevelSetInteractions_.contactHistoryRanges().upload(stream);
                }
            }
#endif
            throw;
        }

#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
        if (stepIndex_ == 0 && stepIndex_ < totalSteps_)
        {
            try
            {
#if FUNDEMGAMMA_HAS_CUDA
                download(cudaStreamPerThread);
#endif
                writeAnimationFrame();
            }
            catch (...)
            {
                std::string finalizationError;
                try
                {
                    finalize();
                }
                catch (const std::exception& error)
                {
                    finalizationError = std::string("Finalization failed after a solver output error: ") + error.what();
                }
                if (!finalizationError.empty())
                {
                    std::throw_with_nested(std::runtime_error(finalizationError));
                }
                throw;
            }
        }
#endif
    }

#if FUNDEMGAMMA_HAS_CUDA
    void DEMSolver::download(cudaStream_t stream)
    {
        if (executionMode_ == DEMExecutionMode::Cpu)
        {
            return;
        }

        spheres_.download(stream);
        sphereSphereInteractions_.contactRanges().download(stream);
        sphereSphereInteractions_.contacts().download(stream);
        sphereSphereInteractions_.bonds().download(stream);
        sphereLevelSetInteractions_.contactRanges().download(stream);
        sphereLevelSetInteractions_.contacts().download(stream);
        sphereLevelSetInteractions_.bonds().download(stream);
        if (executionMode_ == DEMExecutionMode::Gpu)
        {
            levelSetParticles_.download(stream);
            levelSetLevelSetInteractions_.nodeContactRanges().download(stream);
            levelSetLevelSetInteractions_.contacts().download(stream);
            levelSetLevelSetInteractions_.bonds().download(stream);
        }
    }
#endif

    void DEMSolver::finalize()
    {
        if (state_ != DEMSolverState::Stepping)
        {
            throw std::logic_error("DEMSolver::finalize() requires DEMSolverState::Stepping.");
        }

#if FUNDEMGAMMA_HAS_CUDA
        if (executionMode_ != DEMExecutionMode::Cpu)
        {
            const cudaStream_t stream = cudaStreamPerThread;
            spheres_.download(stream);
            sphereSphereInteractions_.download(stream);
            sphereLevelSetInteractions_.download(stream);
            if (executionMode_ == DEMExecutionMode::Gpu)
            {
                levelSetParticles_.download(stream);
                levelSetLevelSetInteractions_.download(stream);
            }
        }
#endif
        state_ = DEMSolverState::Configurating;
    }

    void DEMSolver::run()
    {
        if (state_ != DEMSolverState::Stepping && stepIndex_ >= totalSteps_)
        {
            return;
        }

        initialize();

        while (stepIndex_ < totalSteps_)
        {
            step();
#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
            if (stepIndex_ % animationOutputIntervalSteps_ != 0)
            {
                continue;
            }

            try
            {
#if FUNDEMGAMMA_HAS_CUDA
                download(cudaStreamPerThread);
#endif

                writeAnimationFrame();
            }
            catch (...)
            {
                std::string finalizationError;
                try
                {
                    finalize();
                }
                catch (const std::exception& error)
                {
                    finalizationError = std::string("Finalization failed after a solver output error: ") + error.what();
                }
                if (!finalizationError.empty())
                {
                    std::throw_with_nested(std::runtime_error(finalizationError));
                }
                throw;
            }
#endif
        }

        finalize();
        writeFinalOutput();
    }

    void DEMSolver::step()
    {
        if (state_ != DEMSolverState::Stepping)
        {
            throw std::logic_error("DEMSolver::step() requires DEMSolverState::Stepping.");
        }

        const Real halfTimeStep = 0.5 * timeStep_;
        const std::size_t previousStep = stepIndex_;
        const Real previousTime = time_;
#if FUNDEMGAMMA_HAS_CUDA
        const cudaStream_t stream = cudaStreamPerThread;
#endif
        try
        {
            if (executionMode_ == DEMExecutionMode::Cpu)
            {
                launchIntegrateVelocitiesCpu(halfTimeStep);
                launchIntegratePosesCpu(timeStep_);
                ++stepIndex_;
                time_ += timeStep_;
                updateParticleGridCellMappingsCpu();
                updateParticleLoadsCpu(timeStep_);
                launchIntegrateVelocitiesCpu(halfTimeStep);
            }
#if FUNDEMGAMMA_HAS_CUDA
            else if (executionMode_ == DEMExecutionMode::Gpu)
            {
                launchIntegrateVelocitiesGpu(halfTimeStep, stream);
                launchIntegratePosesGpu(timeStep_, stream);
                ++stepIndex_;
                time_ += timeStep_;
                updateParticleGridCellMappingsGpu(stream);
                updateParticleLoadsGpu(timeStep_, stream);
                launchIntegrateVelocitiesGpu(halfTimeStep, stream);
            }
            else if (executionMode_ == DEMExecutionMode::Hybrid)
            {
                launchIntegrateVelocitiesHybrid(halfTimeStep, stream);
                launchIntegratePosesHybrid(timeStep_, stream);
                ++stepIndex_;
                time_ += timeStep_;
                updateParticleGridCellMappingsHybrid(stream);
                updateParticleLoadsHybrid(timeStep_, stream);
                launchIntegrateVelocitiesHybrid(halfTimeStep, stream);
            }

            if (executionMode_ != DEMExecutionMode::Cpu)
            {
                throwOnCudaError(cudaStreamSynchronize(stream));
            }
#endif
        }
        catch (...)
        {
#if FUNDEMGAMMA_HAS_CUDA
            if (executionMode_ != DEMExecutionMode::Cpu)
            {
                cudaStreamSynchronize(stream);
            }
#endif
            sphereSphereVerletNeighbors_.invalidateNeighbors();
            sphereLevelSetVerletNeighbors_.invalidateNeighbors();
            levelSetLevelSetInteractions_.invalidateParticleNeighborCache();
            stepIndex_ = previousStep;
            time_ = previousTime;
            throw;
        }
    }

    void DEMSolver::loadFastStart(const std::filesystem::path& path)
    {
#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
        if (hasInitialized_ || !fastStartInputPath_.empty() ||
            spheres_.size() || levelSetParticles_.size() || geometries_.size() || particleMaterials_.size() ||
            bondMaterials_.size() || linearContactMaterials_.size() || levelSetContactMaterials_.size())
        {
            throw std::logic_error("Load a fast-start file into a fresh DEM solver before adding its model.");
        }

        auto inputPath = std::filesystem::canonical(path);
        FastStartData data;
        readFastStartFile(data, inputPath, [this](const FastStartFile& file, const FastStartData& DEMData)
        {
            readFastStartExtension(file, DEMData);
        }, fastStartExtensionKind());

        geometries_.swapRowsHost(data.geometries_);
        particleMaterials_.replaceRowsHost(std::move(data.particleMaterials_));
        bondMaterials_.replaceRowsHost(std::move(data.bondMaterials_));
        linearContactMaterials_.replaceRowsHost(std::move(data.linearContactMaterials_));
        levelSetContactMaterials_.replaceRowsHost(std::move(data.levelSetContactMaterials_));
        spheres_.replaceRowsHost(std::move(data.spheres_));
        levelSetParticles_.replaceRowsHost(std::move(data.levelSetParticles_));
        sphereSphereInteractions_.bonds().replaceRowsHost(std::move(data.sphereSphereBonds_));
        sphereLevelSetInteractions_.bonds().replaceRowsHost(std::move(data.sphereLevelSetBonds_));
        levelSetLevelSetInteractions_.bonds().replaceRowsHost(std::move(data.levelSetLevelSetBonds_));

        const auto installContacts = [](auto& ranges, auto& contacts, auto& batch)
        {
            ranges.replaceRowsHost(std::move(batch.ranges_));
            contacts.replaceRowsHost(std::move(batch.rows_));
        };
        installContacts(sphereSphereInteractions_.contactRanges(), sphereSphereInteractions_.contacts(),
                        data.sphereSphereContacts_);
        installContacts(sphereLevelSetInteractions_.contactRanges(), sphereLevelSetInteractions_.contacts(),
                        data.sphereLevelSetContacts_);
        installContacts(levelSetLevelSetInteractions_.nodeContactRanges(), levelSetLevelSetInteractions_.contacts(),
                        data.levelSetLevelSetContacts_);

        minimumBoundary_ = data.minimumBoundary_;
        maximumBoundary_ = data.maximumBoundary_;
        gravity_ = data.gravity_;
        periodicAxes_ = data.periodicAxes_;
        timeStep_ = data.timeStep_;
        fastStartInputPath_.swap(inputPath);
        fastStartInputExtensionPath_.swap(data.extensionPath_);
#else
        (void)path;
        throw std::logic_error("Fast-start reading requires HDF5 support.");
#endif
    }

    std::string_view DEMSolver::fastStartExtensionKind() const noexcept
    {
        return {};
    }

    void DEMSolver::readFastStartExtension(const FastStartFile&, const FastStartData&)
    {
    }

    void DEMSolver::writeFastStartExtension(const FastStartFile&) const
    {
    }

    void DEMSolver::writeFinalOutput()
    {
#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
        const auto outputDirectory = std::filesystem::weakly_canonical(std::filesystem::absolute(outputDirectory_));
        const auto archivePath = outputDirectory / k_fastStartFileName;
        const auto previousExtension = findFastStartExtensionPath(archivePath);
        const FastStartOutput output{
            geometries_, particleMaterials_, bondMaterials_, linearContactMaterials_, levelSetContactMaterials_,
            spheres_, levelSetParticles_, sphereSphereInteractions_, sphereLevelSetInteractions_,
            levelSetLevelSetInteractions_, minimumBoundary_, maximumBoundary_, gravity_, periodicAxes_,
            stepIndex_, time_, timeStep_};
        writeFastStartFile(archivePath, output, [this](const FastStartFile& file)
        {
            writeFastStartExtension(file);
        }, fastStartExtensionKind());

        const bool preservesInputExtension = archivePath != fastStartInputPath_ &&
                                             previousExtension == fastStartInputExtensionPath_;
        if (!previousExtension.empty() && !preservesInputExtension)
        {
            std::error_code error;
            std::filesystem::remove(previousExtension, error);
        }
        writeAnimationScene(outputDirectory / "animation", minimumBoundary_, maximumBoundary_, levelSetParticles_);
#endif
    }

    void DEMSolver::writeAnimationFrame()
    {
#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
        if (!hasInitialized_)
        {
            throw std::logic_error("DEMSolver::writeAnimationFrame() requires a successfully initialized model.");
        }

        const auto animationDirectory = std::filesystem::path(outputDirectory_) / "animation";
        std::ostringstream frameName;
        frameName << "frame_step_" << std::setfill('0') << std::setw(12) << stepIndex_ << ".vtkhdf";
        const auto framePath = animationDirectory / frameName.str();
        if (std::filesystem::exists(framePath))
        {
            return;
        }

        fundem::writeAnimationFrame(
            framePath, spheres_, levelSetParticles_, sphereSphereInteractions_, sphereLevelSetInteractions_,
            levelSetLevelSetInteractions_, stepIndex_, time_, timeStep_, animationOutputFields_);
        writeAnimationScene(animationDirectory, minimumBoundary_, maximumBoundary_, levelSetParticles_);
        std::cout << "[FunDEM Animation] Step " << stepIndex_ << '/' << totalSteps_ << ", time " << time_ << " s, "
                  << framePath.filename().string() << std::endl;
#else
        throw std::logic_error("DEMSolver::writeAnimationFrame() requires HDF5 output support.");
#endif
    }

    void DEMSolver::initializeParticleLoads()
    {
#if FUNDEMGAMMA_HAS_CUDA
        const cudaStream_t stream = cudaStreamPerThread;
#endif
        try
        {
            if (executionMode_ == DEMExecutionMode::Cpu)
            {
                updateParticleGridCellMappingsCpu();
                updateParticleLoadsCpu(0);
            }
#if FUNDEMGAMMA_HAS_CUDA
            else if (executionMode_ == DEMExecutionMode::Gpu)
            {
                updateParticleGridCellMappingsGpu(stream);
                updateParticleLoadsGpu(0, stream);
            }
            else if (executionMode_ == DEMExecutionMode::Hybrid)
            {
                updateParticleGridCellMappingsHybrid(stream);
                updateParticleLoadsHybrid(0, stream);
            }

            if (executionMode_ != DEMExecutionMode::Cpu)
            {
                throwOnCudaError(cudaStreamSynchronize(stream));
            }
#endif
        }
        catch (...)
        {
#if FUNDEMGAMMA_HAS_CUDA
            if (executionMode_ != DEMExecutionMode::Cpu)
            {
                cudaStreamSynchronize(stream);
            }
#endif
            throw;
        }
    }

    void DEMSolver::applyPrescribedMotionCpu(
        const DEMParticleMotionHost<Sphere>&,
        const DEMParticleMotionHost<LevelSetParticle>&,
        std::size_t)
    {
    }

#if FUNDEMGAMMA_HAS_CUDA
    void DEMSolver::applyPrescribedMotionGpu(
        const DEMParticleMotionDevice<SphereStorage>&,
        const DEMParticleMotionDevice<LevelSetParticleStorage>&,
        std::size_t,
        cudaStream_t)
    {
    }

    void DEMSolver::applyPrescribedMotionHybrid(
        const DEMParticleMotionDevice<SphereStorage>& sphereMotion,
        const DEMParticleMotionHost<LevelSetParticle>& levelSetParticleMotion,
        std::size_t evaluationStep,
        cudaStream_t stream)
    {
        applyPrescribedMotionCpu({}, levelSetParticleMotion, evaluationStep);
        applyPrescribedMotionGpu(sphereMotion, {}, evaluationStep, stream);
    }

    void DEMSolver::applyExternalLoadsGpu(
        const DEMParticleStatesDevice<SphereStorage>&,
        const DEMParticleStatesDevice<LevelSetParticleStorage>&,
        const SphereRelatedInteractionStorage&,
        const SphereRelatedInteractionStorage&,
        const LevelSetInteractionStorage&,
        std::size_t,
        cudaStream_t)
    {
    }
#endif

    void DEMSolver::applyExternalLoadsCpu(
        const DEMParticleStatesHost<Sphere>&,
        const DEMParticleStatesHost<LevelSetParticle>&,
        const SphereRelatedInteractionStorage&,
        const SphereRelatedInteractionStorage&,
        const LevelSetInteractionStorage&,
        std::size_t)
    {
    }

#if FUNDEMGAMMA_HAS_CUDA
    void DEMSolver::applyExternalLoadsHybrid(
        const DEMParticleStatesDevice<SphereStorage>& sphereStates,
        const DEMParticleStatesHost<LevelSetParticle>& levelSetParticleStates,
        const SphereRelatedInteractionStorage& sphereSphereInteractions,
        const SphereRelatedInteractionStorage& sphereLevelSetInteractions,
        const LevelSetInteractionStorage::ConstHostView&,
        std::size_t evaluationStep,
        cudaStream_t stream)
    {
        applyExternalLoadsCpu(
            DEMParticleStatesHost<Sphere>{}, levelSetParticleStates, sphereSphereInteractions,
            sphereLevelSetInteractions, levelSetLevelSetInteractions_, evaluationStep);
        applyExternalLoadsGpu(
            sphereStates, DEMParticleStatesDevice<LevelSetParticleStorage>{}, sphereSphereInteractions,
            sphereLevelSetInteractions, levelSetLevelSetInteractions_, evaluationStep, stream);
    }
#endif

    void DEMSolver::applyCouplingCpu(
        const DEMParticleStatesHost<Sphere>&,
        const DEMParticleStatesHost<LevelSetParticle>&)
    {
    }

#if FUNDEMGAMMA_HAS_CUDA
    void DEMSolver::applyCouplingGpu(
        const DEMParticleStatesDevice<SphereStorage>&,
        const DEMParticleStatesDevice<LevelSetParticleStorage>&,
        cudaStream_t)
    {
    }
#endif
} // namespace fundem
