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
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace fundem
{
    namespace
    {
        constexpr const char* k_axisNames[] = {"X", "Y", "Z"};

#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
        constexpr const char* k_fastStartFileName = "restart.fstart";

        bool containsInputPath(const std::filesystem::path& entry, const std::filesystem::path& input)
        {
            const auto relative = input.lexically_relative(entry);
            return !relative.empty() && *relative.begin() != "..";
        }
#endif

        /// Bounds the reach of all eligible periodic pairs using the existing grid-level radii [m].
        Real computeMaximumPeriodicPairSearchReach(
            const SpatialGridStorage& masterGrid, const SpatialGridStorage& slaveGrid)
        {
            const bool samePopulation = &masterGrid == &slaveGrid;
            Real maximumPairSearchReach = 0;
            for (int masterLevelIndex = 0; masterLevelIndex < masterGrid.gridLevelCount(); ++masterLevelIndex)
            {
                const auto& masterLevel = masterGrid.gridLevel(masterLevelIndex);
                const int masterCount = masterGrid.particleCount(masterLevelIndex);
                if (masterCount == 0 || (samePopulation && masterLevel.isFixedParticleGridLevel))
                {
                    continue;
                }
                for (int slaveLevelIndex = 0; slaveLevelIndex < slaveGrid.gridLevelCount(); ++slaveLevelIndex)
                {
                    const auto& slaveLevel = slaveGrid.gridLevel(slaveLevelIndex);
                    const int slaveCount = slaveGrid.particleCount(slaveLevelIndex);
                    if (slaveCount == 0 ||
                        (samePopulation && masterLevelIndex == slaveLevelIndex && masterCount == 1) ||
                        (masterLevel.isFixedParticleGridLevel && slaveLevel.isFixedParticleGridLevel))
                    {
                        continue;
                    }
                    maximumPairSearchReach = std::max(
                        maximumPairSearchReach, 0.5 * masterLevel.maximumParticleDiameter + slaveLevel.maximumSearchRadius);
                }
            }
            return maximumPairSearchReach;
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
        if (hasEnteredInitialization_)
        {
            throw std::logic_error("Execution settings are locked after the first call to initialize().");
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
        if (hasEnteredInitialization_)
        {
            throw std::logic_error("Execution settings are locked after the first call to initialize().");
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
        if (hasEnteredInitialization_)
        {
            throw std::logic_error("Execution settings are locked after the first call to initialize().");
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
        if (initializationIndex_ != 0 && hasPeriodicAxes(periodicAxes_))
        {
            for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
            {
                if (periodicAxes_[axis] &&
                    (minimumBoundary_[axis] != minimumBoundary[axis] ||
                     maximumBoundary_[axis] != maximumBoundary[axis]))
                {
                    throw std::logic_error(
                        "Periodic domain bounds are fixed after the first successful initialization.");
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
        if (initializationIndex_ != 0)
        {
            throw std::logic_error("Periodic axes are fixed after the first successful initialization.");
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
        if (hasEnteredInitialization_)
        {
            throw std::logic_error("Output settings are locked after the first call to initialize().");
        }
        if (directory.empty())
        {
            throw std::invalid_argument("The output directory must contain a path.");
        }
        outputDirectory_ = directory;
    }

    void DEMSolver::setAnimationOutputIntervalSteps(std::size_t intervalSteps)
    {
        if (hasEnteredInitialization_)
        {
            throw std::logic_error("Output settings are locked after the first call to initialize().");
        }
        if (intervalSteps == 0)
        {
            throw std::invalid_argument("The animation output interval must be positive.");
        }
        animationOutputIntervalSteps_ = intervalSteps;
    }

    void DEMSolver::setAnimationOutputFields(const AnimationOutputFields& extraFields)
    {
        if (hasEnteredInitialization_)
        {
            throw std::logic_error("Output settings are locked after the first call to initialize().");
        }
        animationOutputFields_ = AnimationOutputFields{extraFields};
    }

    void DEMSolver::validateSphereRadiiAgainstLevelSetGridBoundaries() const
    {
        const std::size_t sphereCount = spheres_.size();
        const std::size_t geometryCount = geometries_.size();
        if (sphereCount == 0 || geometryCount == 0)
        {
            return;
        }

        Real maximumSphereRadius = 0;
        for (std::size_t sphereIndex = 0; sphereIndex < sphereCount; ++sphereIndex)
        {
            maximumSphereRadius = std::max(maximumSphereRadius, spheres_.host(sphereIndex).radius());
        }

        for (std::size_t geometryIndex = 0; geometryIndex < geometryCount; ++geometryIndex)
        {
            const auto& counts = geometries_.geometry(geometryIndex).gridNodeCountsPerAxis();
            const auto* signedDistances = geometries_.signedDistanceData(geometryIndex);
            const int rowStride = counts[0];
            const int planeStride = rowStride * counts[1];
            const int lastX = counts[0] - 1;
            const int lastY = counts[1] - 1;
            const int lastZ = counts[2] - 1;
            Real minimumPositiveBoundaryDistance = std::numeric_limits<Real>::infinity();
            const auto includeBoundarySample = [&](int nodeIndex)
            {
                const Real distance = signedDistances[nodeIndex].value();
                if (distance > 0)
                {
                    minimumPositiveBoundaryDistance = std::min(minimumPositiveBoundaryDistance, distance);
                }
            };

            for (int z = 0; z <= lastZ; ++z)
            {
                for (int y = 0; y <= lastY; ++y)
                {
                    const int firstNode = z * planeStride + y * rowStride;
                    if (z == 0 || z == lastZ || y == 0 || y == lastY)
                    {
                        for (int x = 0; x <= lastX; ++x)
                        {
                            includeBoundarySample(firstNode + x);
                        }
                    }
                    else
                    {
                        includeBoundarySample(firstNode);
                        includeBoundarySample(firstNode + lastX);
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

    void DEMSolver::validatePeriodicContactSearchReach() const
    {
        if (!hasPeriodicAxes(periodicAxes_))
        {
            return;
        }
        const Vec3 periodLengths = maximumBoundary_ - minimumBoundary_;
        const Real maximumContactSearchReach = std::max({
            computeMaximumPeriodicPairSearchReach(sphereSpatialGrid_, sphereSpatialGrid_),
            computeMaximumPeriodicPairSearchReach(sphereSpatialGrid_, levelSetParticleSpatialGrid_),
            computeMaximumPeriodicPairSearchReach(levelSetParticleSpatialGrid_, levelSetParticleSpatialGrid_)});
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
        hasEnteredInitialization_ = true;
#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
        const bool isFirstInitialization = initializationIndex_ == 0;
        const bool restoringFastStart = isFirstInitialization && !fastStartInputPath_.empty();
#endif

        try
        {
            validateSphereRadiiAgainstLevelSetGridBoundaries();
            validatePeriodicDomainLengths();
            linearContactMaterials_.ensureParticleMaterialCount(particleMaterials_.size());
            levelSetContactMaterials_.ensureParticleMaterialCount(particleMaterials_.size());
            sphereSpatialGrid_.build(spheres_, minimumBoundary_, maximumBoundary_);
            levelSetParticleSpatialGrid_.build(levelSetParticles_, geometries_, minimumBoundary_, maximumBoundary_);
            validatePeriodicContactSearchReach();
            sphereSphereInteractions_.build(spheres_);
            sphereLevelSetInteractions_.build(spheres_);
            levelSetLevelSetInteractions_.build(levelSetParticles_, geometries_);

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
                sphereLevelSetInteractions_.upload(stream);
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
                sphereLevelSetInteractions_.upload(stream);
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
                const auto publishedExtension = findFastStartExtensionPath(resolvedOutputDirectory / k_fastStartFileName);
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
            initializationIndex_++;
            state_ = DEMSolverState::Stepping;
        }
        catch (...)
        {
            state_ = DEMSolverState::Configurating;
            throw;
        }

        if (stepIndex_ >= totalSteps_)
        {
            return;
        }
#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
        if (restoringFastStart)
        {
            // The next velocity-Verlet half kick uses the accepted forces and torques from the file.
            return;
        }
#endif
        initializeParticleLoads();

#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
        if (isFirstInitialization)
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
            stepIndex_ = previousStep;
            time_ = previousTime;
            throw;
        }
    }

    void DEMSolver::loadFastStart(const std::filesystem::path& path)
    {
#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
        if (hasEnteredInitialization_ || !fastStartInputPath_.empty() ||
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

        geometries_.swapRowsHost(data.geometries);
        particleMaterials_.replaceRowsHost(std::move(data.particleMaterials));
        bondMaterials_.replaceRowsHost(std::move(data.bondMaterials));
        linearContactMaterials_.replaceRowsHost(std::move(data.linearContactMaterials));
        levelSetContactMaterials_.replaceRowsHost(std::move(data.levelSetContactMaterials));
        spheres_.replaceRowsHost(std::move(data.spheres));
        levelSetParticles_.replaceRowsHost(std::move(data.levelSetParticles));
        sphereSphereInteractions_.bonds().replaceRowsHost(std::move(data.sphereSphereBonds));
        sphereLevelSetInteractions_.bonds().replaceRowsHost(std::move(data.sphereLevelSetBonds));
        levelSetLevelSetInteractions_.bonds().replaceRowsHost(std::move(data.levelSetLevelSetBonds));

        const auto installContacts = [](auto& ranges, auto& contacts, auto& batch)
        {
            ranges.replaceRowsHost(std::move(batch.ranges));
            contacts.replaceRowsHost(std::move(batch.rows));
        };
        installContacts(sphereSphereInteractions_.contactRanges(), sphereSphereInteractions_.contacts(),
                        data.sphereSphereContacts);
        installContacts(sphereLevelSetInteractions_.contactRanges(), sphereLevelSetInteractions_.contacts(),
                        data.sphereLevelSetContacts);
        installContacts(levelSetLevelSetInteractions_.nodeContactRanges(), levelSetLevelSetInteractions_.contacts(),
                        data.levelSetLevelSetContacts);

        minimumBoundary_ = data.minimumBoundary;
        maximumBoundary_ = data.maximumBoundary;
        gravity_ = data.gravity;
        periodicAxes_ = data.periodicAxes;
        stepIndex_ = data.stepIndex;
        totalSteps_ = data.stepIndex;
        time_ = data.time;
        timeStep_ = data.timeStep;
        fastStartInputPath_.swap(inputPath);
        fastStartInputExtensionPath_.swap(data.extensionPath);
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
        if (initializationIndex_ == 0)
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
