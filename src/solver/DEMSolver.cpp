/// @file DEMSolver.cpp
#include "DEMSolver.h"

#if FUNDEMGAMMA_HAS_CUDA
#include "data/CudaStatus.h"
#include <cuda_runtime_api.h>
#endif
#include "execution/sharedCore/periodicBoundary.h"
#if defined(FUNDEMGAMMA_HAS_HDF5)
#include "data/ParaViewOutput.h"
#include "data/FastStart.h"

#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <system_error>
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
#include <utility>
#include <vector>

namespace fundem
{
    namespace
    {
        constexpr const char* k_axisNames[] = {"X", "Y", "Z"};
        constexpr Real k_levelSetParticleVerletDiameterFraction = 0.05;

#if FUNDEMGAMMA_HAS_CUDA
        /// Selects a visible CUDA device before changing the requested execution mode.
        void selectGpuDevice(int gpuDeviceId)
        {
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
        }
#endif
    } // namespace

    void DEMSolver::requireConfigurable() const
    {
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("Model additions and DEMSolver settings are locked until finalize().");
        }
    }

    void DEMSolver::requireBeforeInitialization() const
    {
        if (hasInitialized_)
        {
            throw std::logic_error("Execution and output settings are locked after initialization begins.");
        }
    }

    std::size_t DEMSolver::add(const ParticleMaterial& particleMaterial)
    {
        requireConfigurable();
        return particleMaterials_.add(particleMaterial);
    }

    std::size_t DEMSolver::add(const BondMaterial& bondMaterial)
    {
        requireConfigurable();
        return bondMaterials_.add(bondMaterial);
    }

    std::size_t DEMSolver::add(const LinearContactMaterial& contactMaterial)
    {
        requireConfigurable();
        // Contact materials can be bound against a different material table before insertion.
        (void)particleMaterials_.host(static_cast<std::size_t>(contactMaterial.firstParticleMaterialIndex()));
        (void)particleMaterials_.host(static_cast<std::size_t>(contactMaterial.secondParticleMaterialIndex()));
        return linearContactMaterials_.add(contactMaterial);
    }

    std::size_t DEMSolver::add(const LevelSetContactMaterial& contactMaterial)
    {
        requireConfigurable();
        (void)particleMaterials_.host(static_cast<std::size_t>(contactMaterial.firstParticleMaterialIndex()));
        (void)particleMaterials_.host(static_cast<std::size_t>(contactMaterial.secondParticleMaterialIndex()));
        return levelSetContactMaterials_.add(contactMaterial);
    }

    int DEMSolver::add(const GeometryInput& geometry)
    {
        requireConfigurable();
        return geometries_.add(geometry);
    }

    std::size_t DEMSolver::add(const Sphere& sphere)
    {
        requireConfigurable();
        (void)particleMaterials_.host(static_cast<std::size_t>(sphere.particleMaterialIndex()));
        return spheres_.add(sphere);
    }

    std::size_t DEMSolver::add(const LevelSetParticle& particle)
    {
        requireConfigurable();
        (void)particleMaterials_.host(static_cast<std::size_t>(particle.particleMaterialIndex()));
        (void)geometries_.geometry(static_cast<std::size_t>(particle.geometryIndex()));
        return levelSetParticles_.add(particle);
    }

    std::size_t DEMSolver::add(const Bond& bond)
    {
        requireConfigurable();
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
        requireConfigurable();
        if (stepCount > std::numeric_limits<std::size_t>::max() - stepIndex_)
        {
            throw std::overflow_error("The requested stopping step exceeds the supported step count.");
        }
        totalSteps_ = stepIndex_ + stepCount;
    }

    void DEMSolver::setExecutionCpu(int cpuThreadCount)
    {
        requireBeforeInitialization();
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
        requireBeforeInitialization();
        selectGpuDevice(gpuDeviceId);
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
        requireBeforeInitialization();
        if (cpuThreadCount <= 0)
        {
            throw std::invalid_argument("The CPU thread count must be positive.");
        }
        selectGpuDevice(gpuDeviceId);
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
        requireConfigurable();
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
        requireConfigurable();
        const FixedArray<bool, 3> periodicAxes{periodicX, periodicY, periodicZ};
        if (periodicAxes_ != periodicAxes && (hasInitialized_ || !fastStartInputPath_.empty()))
        {
            throw std::logic_error("Periodic axes are fixed after initialization or checkpoint restore.");
        }
        periodicAxes_ = periodicAxes;
    }

    void DEMSolver::setTimeStep(Real timeStep)
    {
        requireConfigurable();
        if (!isFinite(timeStep) || timeStep <= 0)
        {
            throw std::invalid_argument("The time step must be positive and finite.");
        }
        timeStep_ = timeStep;
    }

    void DEMSolver::setSphereSphereVerletSkin(Real particleVerletSkin)
    {
        requireConfigurable();
        if (!isFiniteNonnegative(particleVerletSkin))
        {
            throw std::invalid_argument("The sphere-sphere Verlet skin must be nonnegative and finite.");
        }
        sphereSphereVerletSkin_ = particleVerletSkin;
    }

    void DEMSolver::setSphereLevelSetVerletSkin(Real particleVerletSkin)
    {
        requireConfigurable();
        if (!isFiniteNonnegative(particleVerletSkin))
        {
            throw std::invalid_argument("The sphere-level-set Verlet skin must be nonnegative and finite.");
        }
        sphereLevelSetVerletSkin_ = particleVerletSkin;
    }

    void DEMSolver::setLevelSetParticleVerletSkin(Real particleVerletSkin, Real surfaceNodeVerletSkin)
    {
        requireConfigurable();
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
    }

    void DEMSolver::setGravity(const Vec3& gravity)
    {
        requireConfigurable();
        if (!isFinite(gravity))
        {
            throw std::invalid_argument("Gravity must be finite.");
        }
        gravity_ = gravity;
    }

    void DEMSolver::setOutputDirectory(const std::string& directory)
    {
        requireBeforeInitialization();
        if (directory.empty())
        {
            throw std::invalid_argument("The output directory must contain a path.");
        }
        outputDirectory_ = directory;
    }

    void DEMSolver::setAnimationOutputIntervalSteps(std::size_t intervalSteps)
    {
        requireBeforeInitialization();
        if (intervalSteps == 0)
        {
            throw std::invalid_argument("The animation output interval must be positive.");
        }
        animationOutputIntervalSteps_ = intervalSteps;
    }

    void DEMSolver::setAnimationOutputFields(const AnimationOutputFields& extraFields)
    {
        requireBeforeInitialization();
        animationOutputFields_ = AnimationOutputFields{extraFields};
    }

    void DEMSolver::validatePeriodicDomainLengths() const
    {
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

    void DEMSolver::initializeContactSearchDistances()
    {
        const bool periodic = hasPeriodicAxes(periodicAxes_);
        const bool computeSkin = !hasExplicitLevelSetParticleVerletSkin_ && hasEligibleLevelSetLevelSetPairs_;
        if (!hasExplicitLevelSetParticleVerletSkin_)
        {
            levelSetParticleVerletSkin_ = 0;
            surfaceNodeVerletSkin_ = 0;
        }
        if (!periodic && !computeSkin)
        {
            return;
        }

        Real largestFixedLevelSetSearchRadius = 0;
        Real largestMobileLevelSetSearchRadius = 0;
        Real levelSetLevelSetPairReach = 0;
        const Real infinity = std::numeric_limits<Real>::infinity();
        Real minimumSolidVolume = infinity;
        Real minimumFallbackRadius = infinity;
        Real minimumSdfGridSpacing = infinity;
        const LevelSetGeometry* firstOwnerGeometry = nullptr;

        // Keep the first occurrence of each mobile geometry so ties still follow particle order.
        std::vector<bool> hasMobileOwner(periodic ? geometries_.size() : 0);
        std::vector<const LevelSetGeometry*> mobileGeometries;
        mobileGeometries.reserve(std::min(hasMobileOwner.size(), levelSetParticles_.size()));
        for (std::size_t particleIndex = 0; particleIndex < levelSetParticles_.size(); ++particleIndex)
        {
            const auto& particle = levelSetParticles_.host(particleIndex);
            const auto& geometry = geometries_.geometry(particle.geometryIndex());
            if (particle.inverseMass() == 0)
            {
                if (periodic)
                {
                    largestFixedLevelSetSearchRadius =
                        std::max(largestFixedLevelSetSearchRadius, geometry.searchBoundingRadius());
                }
                if (computeSkin)
                {
                    minimumSdfGridSpacing = std::min(minimumSdfGridSpacing, geometry.gridSpacing());
                }
                continue;
            }
            if (computeSkin)
            {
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

                // Only the smallest mobile particle (first on ties) cannot be a query target.
                // When a new minimum appears, the previous owner becomes a target.
                const auto* targetGeometry = &geometry;
                if (!firstOwnerGeometry || surfaceBoundingRadius < firstOwnerGeometry->boundingRadius())
                {
                    std::swap(firstOwnerGeometry, targetGeometry);
                }
                if (targetGeometry)
                {
                    minimumSdfGridSpacing = std::min(minimumSdfGridSpacing, targetGeometry->gridSpacing());
                }
            }
            if (!periodic)
            {
                continue;
            }
            if (hasMobileOwner[particle.geometryIndex()])
            {
                // A second copy permits an equal-radius master, the largest possible for this target.
                levelSetLevelSetPairReach = std::max(
                    levelSetLevelSetPairReach, geometry.boundingRadius() + geometry.searchBoundingRadius());
            }
            else
            {
                hasMobileOwner[particle.geometryIndex()] = true;
                mobileGeometries.push_back(&geometry);
                largestMobileLevelSetSearchRadius =
                    std::max(largestMobileLevelSetSearchRadius, geometry.searchBoundingRadius());
            }
        }
        if (!mobileGeometries.empty())
        {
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
            if (largestFixedLevelSetSearchRadius > 0)
            {
                levelSetLevelSetPairReach =
                    std::max(levelSetLevelSetPairReach,
                             mobileGeometries.back()->boundingRadius() + largestFixedLevelSetSearchRadius);
            }
        }

        if (computeSkin)
        {
            // The positive constant pi gives the diameter of a sphere with the same volume.
            const Real minimumParticleDiameter =
                std::min(std::cbrt(minimumSolidVolume) * std::cbrt(6 / k_pi), 2 * minimumFallbackRadius);
            initializeLevelSetParticleVerletSkin(
                levelSetLevelSetPairReach, minimumParticleDiameter, minimumSdfGridSpacing);
        }
        if (!periodic)
        {
            return;
        }

        // Keep the largest mobile sphere and the largest distinct partner, including fixed spheres.
        Real largestMobileSphereRadius = 0;
        Real largestPartnerRadius = 0;
        for (std::size_t sphereIndex = 0; sphereIndex < spheres_.size(); ++sphereIndex)
        {
            const auto& sphere = spheres_.host(sphereIndex);
            Real partnerRadius = sphere.radius();
            if (sphere.inverseMass() != 0 && partnerRadius > largestMobileSphereRadius)
            {
                std::swap(partnerRadius, largestMobileSphereRadius);
            }
            largestPartnerRadius = std::max(largestPartnerRadius, partnerRadius);
        }
        const Real largestSphereRadius = std::max(largestMobileSphereRadius, largestPartnerRadius);
        const Real sphereSpherePairReach = largestMobileSphereRadius + largestPartnerRadius;
        // A mobile geometry can have zero search radius when its SDF has no surface samples.
        Real sphereLevelSetPairReach = mobileGeometries.empty() ? 0 :
            largestSphereRadius + largestMobileLevelSetSearchRadius;
        if (largestMobileSphereRadius > 0 && largestFixedLevelSetSearchRadius > 0)
        {
            sphereLevelSetPairReach =
                std::max(sphereLevelSetPairReach, largestMobileSphereRadius + largestFixedLevelSetSearchRadius);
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

    void DEMSolver::initializeLevelSetParticleVerletSkin(
        Real levelSetLevelSetPairReach, Real minimumParticleDiameter, Real minimumSdfGridSpacing)
    {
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
        levelSetParticleVerletSkin_ = particleVerletSkin;
        surfaceNodeVerletSkin_ = 0.5 * std::min(particleVerletSkin, minimumSdfGridSpacing);
    }

    void DEMSolver::initialize()
    {
        if (stepFailure_)
        {
            std::rethrow_exception(stepFailure_);
        }
        if (state_ != DEMSolverState::Configurating)
        {
            throw std::logic_error("DEMSolver::initialize() requires DEMSolverState::Configurating.");
        }
        const bool isFirstInitialization = !hasInitialized_;
        hasInitialized_ = true;

        try
        {
            validatePeriodicDomainLengths();
            linearContactMaterials_.ensureParticleMaterialCount(particleMaterials_.size());
            levelSetContactMaterials_.ensureParticleMaterialCount(particleMaterials_.size());
            sphereSpatialGrid_.build(spheres_, minimumBoundary_, maximumBoundary_);
            // Sphere spatial levels store exact radii, including the separate fixed level.
            Real maximumSphereRadius = 0;
            for (int spatialGridLevelIndex = 0; spatialGridLevelIndex < sphereSpatialGrid_.gridLevelCount();
                 ++spatialGridLevelIndex)
            {
                maximumSphereRadius = std::max(
                    maximumSphereRadius, sphereSpatialGrid_.gridLevel(spatialGridLevelIndex).maximumSearchRadius_);
            }
            geometries_.buildSphereContactEnvelopes(maximumSphereRadius);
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

            initializeContactSearchDistances();

            sphereSphereInteractions_.build(spheres_);
            sphereLevelSetInteractions_.build(spheres_);
            levelSetLevelSetInteractions_.build(levelSetParticles_, geometries_);
            const bool cacheSpherePairs = hasEligibleSphereSpherePairs_ && sphereSphereVerletSkin_ > 0;
            const bool cacheMixedPairs = hasEligibleSphereLevelSetPairs_ && sphereLevelSetVerletSkin_ > 0;
            sphereSphereVerletNeighbors_.reset(cacheSpherePairs ? spheres_.size() : 0);
            sphereLevelSetVerletNeighbors_.reset(
                cacheMixedPairs ? spheres_.size() : 0, cacheMixedPairs ? levelSetParticles_.size() : 0);

#if FUNDEMGAMMA_HAS_CUDA
            const cudaStream_t stream = cudaStreamPerThread;
            switch (executionMode_)
            {
            case DEMExecutionMode::Cpu:
                break;
            case DEMExecutionMode::Gpu:
            case DEMExecutionMode::Hybrid:
                particleMaterials_.upload(stream);
                linearContactMaterials_.upload(stream);
                bondMaterials_.upload(stream);
                geometries_.uploadForContactSearch(stream);
                spheres_.upload(stream);
                levelSetParticles_.upload(stream);
                sphereSpatialGrid_.upload(stream);
                sphereSphereInteractions_.upload(stream);
                if (cacheSpherePairs)
                {
                    sphereSphereVerletNeighbors_.upload(stream);
                }
                sphereLevelSetInteractions_.upload(stream);
                if (cacheMixedPairs)
                {
                    sphereLevelSetVerletNeighbors_.upload(stream);
                }
                if (executionMode_ == DEMExecutionMode::Gpu || hasEligibleSphereLevelSetPairs_)
                {
                    levelSetParticleSpatialGrid_.upload(stream);
                }
                if (executionMode_ == DEMExecutionMode::Gpu)
                {
                    levelSetContactMaterials_.upload(stream);
                    levelSetLevelSetInteractions_.upload(stream);
                }
                break;
            }
#endif

#if defined(FUNDEMGAMMA_HAS_HDF5)
            const std::filesystem::path outputDirectory(outputDirectory_);
            if (isFirstInitialization)
            {
                prepareOutputDirectory(outputDirectory, fastStartInputPath_, fastStartInputExtensionPath_);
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
                cudaStreamSynchronize(stream);
                cudaSolverGraph_.reset();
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

#if defined(FUNDEMGAMMA_HAS_HDF5)
        if (stepIndex_ == 0 && stepIndex_ < totalSteps_)
        {
            writeAnimationFrame();
        }
#endif
    }

#if FUNDEMGAMMA_HAS_CUDA
    void DEMSolver::download(cudaStream_t stream)
    {
        if (state_ != DEMSolverState::Stepping || executionMode_ == DEMExecutionMode::Cpu)
        {
            return;
        }

        // The host already owns radius, geometry identifiers and bond endpoints. A custom
        // reader may inspect any field of its own row, so keep that table complete.
        if (animationOutputFields_.spheres_.empty())
        {
            spheres_.download<PointMass::PositionField, PointMass::VelocityField>(stream);
        }
        else
        {
            spheres_.download(stream);
        }

        const auto downloadInteractions = [&](auto& interactions, const auto& extraContactFields)
        {
            const auto activeRows = static_cast<std::size_t>(interactions.contactCount());
            auto& contacts = interactions.contacts();
            if (extraContactFields.empty())
            {
                contacts.template downloadPrefix<Contact::MasterParticleIndexField, Contact::SlaveParticleIndexField,
                    Contact::PointField, Contact::NormalField, Contact::ForceField>(activeRows, stream);
            }
            else
            {
                contacts.downloadPrefix(activeRows, stream);
            }
            if (animationOutputFields_.bonds_.empty())
            {
                interactions.bonds().template download<Bond::PointField, Bond::NormalField, Bond::DamageFactorField>(
                    stream);
            }
            else
            {
                interactions.bonds().download(stream);
            }
        };

        sphereSphereInteractions_.contactRanges().download(stream);
        downloadInteractions(sphereSphereInteractions_, animationOutputFields_.sphereRelatedContacts_);
        sphereLevelSetInteractions_.contactRanges().download(stream);
        downloadInteractions(sphereLevelSetInteractions_, animationOutputFields_.sphereRelatedContacts_);
        if (executionMode_ == DEMExecutionMode::Gpu)
        {
            if (animationOutputFields_.levelSetParticles_.empty())
            {
                levelSetParticles_.download<
                    PointMass::PositionField, PointMass::VelocityField, RigidBody::OrientationField>(stream);
            }
            else
            {
                levelSetParticles_.download(stream);
            }
            levelSetLevelSetInteractions_.nodeContactRanges().download(stream);
            downloadInteractions(levelSetLevelSetInteractions_, animationOutputFields_.levelSetContacts_);
        }
    }
#endif

    void DEMSolver::finalize()
    {
        if (stepFailure_)
        {
            std::rethrow_exception(stepFailure_);
        }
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
            // Keep the graph available while a failed download leaves this run in Stepping.
            cudaSolverGraph_.reset();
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
#if FUNDEMGAMMA_HAS_CUDA
            if (executionMode_ == DEMExecutionMode::Gpu)
            {
#if defined(FUNDEMGAMMA_HAS_HDF5)
                const auto stepsToFrame = animationOutputIntervalSteps_ - stepIndex_ % animationOutputIntervalSteps_;
                advanceGpuSteps(stepIndex_ + std::min(stepsToFrame, totalSteps_ - stepIndex_));
#else
                advanceGpuSteps(totalSteps_);
#endif
            }
            else
#endif
            {
                step();
            }
#if defined(FUNDEMGAMMA_HAS_HDF5)
            if (stepIndex_ < totalSteps_ && stepIndex_ % animationOutputIntervalSteps_ == 0)
            {
                writeAnimationFrame(false);
            }
#endif
        }

        finalize();
        writeFinalOutput();
    }

    void DEMSolver::step()
    {
        if (stepFailure_)
        {
            std::rethrow_exception(stepFailure_);
        }
        if (state_ != DEMSolverState::Stepping)
        {
            throw std::logic_error("DEMSolver::step() requires DEMSolverState::Stepping.");
        }

        const std::size_t previousStep = stepIndex_;
        const Real previousTime = time_;
#if FUNDEMGAMMA_HAS_CUDA
        const cudaStream_t stream = cudaStreamPerThread;
#endif
        try
        {
            switch (executionMode_)
            {
            case DEMExecutionMode::Cpu:
                launchIntegrateVelocitiesCpu();
                launchIntegratePosesCpu();
                ++stepIndex_;
                time_ += timeStep_;
                prepareParticleInteractionsCpu();
                updateParticleLoadsCpu(timeStep_);
                launchIntegrateVelocitiesCpu();
                break;

            case DEMExecutionMode::Gpu:
#if FUNDEMGAMMA_HAS_CUDA
                launchIntegrateVelocitiesGpu(stream);
                launchIntegratePosesGpu(stream);
                ++stepIndex_;
                time_ += timeStep_;
                prepareParticleInteractionsGpu(stream);
                updateParticleLoadsGpu(timeStep_, stream);
                launchIntegrateVelocitiesGpu(stream);
                throwOnCudaError(cudaStreamSynchronize(stream));
#endif
                break;

            case DEMExecutionMode::Hybrid:
#if FUNDEMGAMMA_HAS_CUDA
                launchIntegrateVelocitiesHybrid(stream);
                launchIntegratePosesHybrid(stream);
                ++stepIndex_;
                time_ += timeStep_;
                prepareParticleInteractionsHybrid(stream);
                updateParticleLoadsHybrid(timeStep_, stream);
                launchIntegrateVelocitiesHybrid(stream);
                throwOnCudaError(cudaStreamSynchronize(stream));
#endif
                break;
            }
        }
        catch (...)
        {
            // The clock identifies the last completed step. The particle tables may already have advanced.
            stepFailure_ = std::current_exception();
#if FUNDEMGAMMA_HAS_CUDA
            if (executionMode_ != DEMExecutionMode::Cpu)
            {
                cudaStreamSynchronize(stream);
                cudaSolverGraph_.reset();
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
#if defined(FUNDEMGAMMA_HAS_HDF5)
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
#if defined(FUNDEMGAMMA_HAS_HDF5)
        // Finalization already downloaded every row. Publish any scheduled frame before the checkpoint.
        const bool finalFrameDue = stepIndex_ % animationOutputIntervalSteps_ == 0;
        if (finalFrameDue)
        {
            writeAnimationFrame();
        }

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
        if (!finalFrameDue)
        {
            writeAnimationScene(outputDirectory / "animation", minimumBoundary_, maximumBoundary_, levelSetParticles_);
        }
#endif
    }

    void DEMSolver::writeAnimationFrame(bool refreshScene)
    {
        if (stepFailure_)
        {
            std::rethrow_exception(stepFailure_);
        }
#if defined(FUNDEMGAMMA_HAS_HDF5)
        if (!hasInitialized_)
        {
            throw std::logic_error("DEMSolver::writeAnimationFrame() requires a successfully initialized model.");
        }

        try
        {
            const auto animationDirectory = std::filesystem::path(outputDirectory_) / "animation";
            std::ostringstream frameName;
            frameName << "frame_step_" << std::setfill('0') << std::setw(12) << stepIndex_ << ".vtkhdf";
            const auto framePath = animationDirectory / frameName.str();
            if (!std::filesystem::exists(framePath))
            {
#if FUNDEMGAMMA_HAS_CUDA
                download(cudaStreamPerThread);
#endif
                fundem::writeAnimationFrame(
                    framePath, spheres_, levelSetParticles_, sphereSphereInteractions_, sphereLevelSetInteractions_,
                    levelSetLevelSetInteractions_, stepIndex_, time_, timeStep_, animationOutputFields_);
                std::cout << "[FunDEM Animation] Step " << stepIndex_ << '/' << totalSteps_ << ", time " << time_ << " s, "
                          << framePath.filename().string() << std::endl;
            }
            if (refreshScene)
            {
                writeAnimationScene(animationDirectory, minimumBoundary_, maximumBoundary_, levelSetParticles_);
            }
        }
        catch (...)
        {
            // Scheduled output follows a complete step. Manual output after finalization has no live run to close.
            if (state_ == DEMSolverState::Stepping)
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
            }
            throw;
        }
#else
        (void)refreshScene;
        throw std::logic_error("DEMSolver::writeAnimationFrame() requires HDF5 output support.");
#endif
    }

    void DEMSolver::initializeParticleLoads()
    {
        if (executionMode_ == DEMExecutionMode::Cpu)
        {
            prepareParticleInteractionsCpu();
            updateParticleLoadsCpu(0);
            return;
        }
#if FUNDEMGAMMA_HAS_CUDA
        const cudaStream_t stream = cudaStreamPerThread;
        prepareCudaSolverGraph(stream);
        if (executionMode_ == DEMExecutionMode::Gpu)
        {
            prepareParticleInteractionsGpu(stream);
            updateParticleLoadsGpu(0, stream);
        }
        else
        {
            prepareParticleInteractionsHybrid(stream);
            updateParticleLoadsHybrid(0, stream);
        }
        throwOnCudaError(cudaStreamSynchronize(stream));
#endif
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
        const std::size_t*,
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
        applyPrescribedMotionGpu(sphereMotion, {}, cudaSolverGraph_->evaluationStepDevice(), stream);
    }

    void DEMSolver::applyExternalLoadsGpu(
        const DEMParticleStatesDevice<SphereStorage>&,
        const DEMParticleStatesDevice<LevelSetParticleStorage>&,
        const SphereRelatedInteractionStorage&,
        const SphereRelatedInteractionStorage&,
        const LevelSetInteractionStorage&,
        const std::size_t*,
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
            sphereLevelSetInteractions, levelSetLevelSetInteractions_, cudaSolverGraph_->evaluationStepDevice(), stream);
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
