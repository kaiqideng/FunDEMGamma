/// @file Solver.cpp
#include "Solver.h"

#include "data/CudaStatus.h"
#include "execution/sharedCore/periodicBoundary.h"
#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
#include "data/StateOutput.h"

#include <exception>
#include <iomanip>
#include <sstream>
#include <utility>
#endif

#include <cuda_runtime_api.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace fundem
{
    namespace
    {
        /// Bounds the reach of all eligible periodic pairs using the existing grid-level radii [m].
        Real computePeriodicPairSearchReach(const SpatialGridStorage& masterGrid, const SpatialGridStorage& slaveGrid)
        {
            const bool samePopulation = &masterGrid == &slaveGrid;
            Real maximumReach = 0;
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
                    maximumReach = std::max(
                        maximumReach, 0.5 * masterLevel.maximumParticleDiameter + slaveLevel.maximumSearchRadius);
                }
            }
            return maximumReach;
        }
    } // namespace

    std::size_t Solver::add(const ParticleMaterial& particleMaterial)
    {
        if (state_ != SolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        return particleMaterials_.add(particleMaterial);
    }

    std::size_t Solver::add(const BondMaterial& bondMaterial)
    {
        if (state_ != SolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        return bondMaterials_.add(bondMaterial);
    }

    std::size_t Solver::add(const LinearContactMaterial& contactMaterial)
    {
        if (state_ != SolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        // Contact materials can be bound against a different material table before insertion.
        (void)particleMaterials_.host(static_cast<std::size_t>(contactMaterial.firstParticleMaterialIndex()));
        (void)particleMaterials_.host(static_cast<std::size_t>(contactMaterial.secondParticleMaterialIndex()));
        return linearContactMaterials_.add(contactMaterial);
    }

    std::size_t Solver::add(const LevelSetContactMaterial& contactMaterial)
    {
        if (state_ != SolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        (void)particleMaterials_.host(static_cast<std::size_t>(contactMaterial.firstParticleMaterialIndex()));
        (void)particleMaterials_.host(static_cast<std::size_t>(contactMaterial.secondParticleMaterialIndex()));
        return levelSetContactMaterials_.add(contactMaterial);
    }

    int Solver::add(const GeometryInput& geometry)
    {
        if (state_ != SolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        return geometries_.add(geometry);
    }

    std::size_t Solver::add(const Sphere& sphere)
    {
        if (state_ != SolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        (void)particleMaterials_.host(static_cast<std::size_t>(sphere.particleMaterialIndex()));
        return spheres_.add(sphere);
    }

    std::size_t Solver::add(const LevelSetParticle& particle)
    {
        if (state_ != SolverState::Configurating)
        {
            throw std::logic_error("Model additions are locked until finalize().");
        }
        (void)particleMaterials_.host(static_cast<std::size_t>(particle.particleMaterialIndex()));
        (void)geometries_.geometry(static_cast<std::size_t>(particle.geometryIndex()));
        return levelSetParticles_.add(particle);
    }

    std::size_t Solver::add(const Bond& bond)
    {
        if (state_ != SolverState::Configurating)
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

    void Solver::addSteps(std::size_t stepCount)
    {
        if (state_ != SolverState::Configurating && state_ != SolverState::OutputPending)
        {
            throw std::logic_error("Solver settings are locked until finalize().");
        }
        if (stepCount > std::numeric_limits<std::size_t>::max() - stepIndex_)
        {
            throw std::overflow_error("The requested stopping step exceeds the supported step count.");
        }
        totalSteps_ = stepIndex_ + stepCount;
    }

    void Solver::setExecutionCpu(int cpuThreadCount)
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
        executionMode_ = ExecutionMode::Cpu;
    }

    void Solver::setExecutionGpu(int gpuDeviceId)
    {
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
        executionMode_ = ExecutionMode::Gpu;
    }

    void Solver::setExecutionHybrid(int cpuThreadCount, int gpuDeviceId)
    {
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
        executionMode_ = ExecutionMode::Hybrid;
    }

    void Solver::setDomain(const Vec3& minimumBoundary, const Vec3& maximumBoundary)
    {
        if (state_ != SolverState::Configurating)
        {
            throw std::logic_error("Solver settings are locked until finalize().");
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

    void Solver::setPeriodicAxes(bool periodicX, bool periodicY, bool periodicZ)
    {
        if (state_ != SolverState::Configurating)
        {
            throw std::logic_error("Solver settings are locked until finalize().");
        }
        const cuda::std::array<bool, 3> periodicAxes{periodicX, periodicY, periodicZ};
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

    void Solver::setTimeStep(Real timeStep)
    {
        if (state_ != SolverState::Configurating)
        {
            throw std::logic_error("Solver settings are locked until finalize().");
        }
        if (!isFinite(timeStep) || timeStep <= 0)
        {
            throw std::invalid_argument("The time step must be positive and finite.");
        }
        timeStep_ = timeStep;
    }

    void Solver::setGravity(const Vec3& gravity)
    {
        if (state_ != SolverState::Configurating)
        {
            throw std::logic_error("Solver settings are locked until finalize().");
        }
        if (!isFinite(gravity))
        {
            throw std::invalid_argument("Gravity must be finite.");
        }
        gravity_ = gravity;
    }

    void Solver::setOutputDirectory(const std::string& directory)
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

    void Solver::setStateOutputIntervalSteps(std::size_t intervalSteps)
    {
        if (hasEnteredInitialization_)
        {
            throw std::logic_error("Output settings are locked after the first call to initialize().");
        }
        if (intervalSteps == 0)
        {
            throw std::invalid_argument("The state output interval must be positive.");
        }
        stateOutputIntervalSteps_ = intervalSteps;
    }

    void Solver::setAnimationOutputIntervalSteps(std::size_t intervalSteps)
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

    void Solver::setAnimationOutputFields(const AnimationOutputFields& extraFields)
    {
        if (hasEnteredInitialization_)
        {
            throw std::logic_error("Output settings are locked after the first call to initialize().");
        }
        animationOutputFields_ = AnimationOutputFields{extraFields};
    }

    void Solver::initialize()
    {
        if (state_ != SolverState::Configurating)
        {
            throw std::logic_error("Solver::initialize() requires SolverState::Configurating.");
        }
        hasEnteredInitialization_ = true;

        try
        {
            const bool usesPeriodicBoundary = hasPeriodicAxes(periodicAxes_);
            const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
            constexpr const char* k_axisNames[] = {"X", "Y", "Z"};
            if (usesPeriodicBoundary)
            {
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
            linearContactMaterials_.ensureParticleMaterialCount(particleMaterials_.size());
            levelSetContactMaterials_.ensureParticleMaterialCount(particleMaterials_.size());
            sphereGrid_.build(spheres_, minimumBoundary_, maximumBoundary_);
            levelSetGrid_.build(levelSetParticles_, geometries_, minimumBoundary_, maximumBoundary_);
            if (usesPeriodicBoundary)
            {
                const Real periodicPairReach = std::max({
                    computePeriodicPairSearchReach(sphereGrid_, sphereGrid_),
                    computePeriodicPairSearchReach(sphereGrid_, levelSetGrid_),
                    computePeriodicPairSearchReach(levelSetGrid_, levelSetGrid_)});
                for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
                {
                    if (periodicAxes_[axis] && periodicPairReach >= 0.5 * domainLength[axis])
                    {
                        throw std::invalid_argument(
                            std::string("Contact search reach must be less than half the period on axis ") +
                            k_axisNames[axis]);
                    }
                }
            }
            sphereSphereInteractions_.build(spheres_);
            sphereLevelSetInteractions_.build(spheres_);
            levelSetLevelSetInteractions_.build(levelSetParticles_, geometries_);

            const cudaStream_t stream = cudaStreamPerThread;
            switch (executionMode_)
            {
            case ExecutionMode::Cpu:
                break;
            case ExecutionMode::Gpu:
                particleMaterials_.upload(stream);
                linearContactMaterials_.upload(stream);
                bondMaterials_.upload(stream);
                geometries_.upload(stream);
                spheres_.upload(stream);
                levelSetParticles_.upload(stream);
                sphereGrid_.upload(stream);
                sphereSphereInteractions_.upload(stream);
                sphereLevelSetInteractions_.upload(stream);
                levelSetContactMaterials_.upload(stream);
                levelSetGrid_.upload(stream);
                levelSetLevelSetInteractions_.upload(stream);
                break;
            case ExecutionMode::Hybrid:
                particleMaterials_.upload(stream);
                linearContactMaterials_.upload(stream);
                bondMaterials_.upload(stream);
                geometries_.upload(stream);
                spheres_.upload(stream);
                levelSetParticles_.upload(stream);
                sphereGrid_.upload(stream);
                sphereSphereInteractions_.upload(stream);
                sphereLevelSetInteractions_.upload(stream);
                break;
            }

            std::size_t initializationIndex = initializationIndex_ + 1;
#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
            const auto animationDirectory = std::filesystem::path(outputDirectory_) / "animation";
            if (initializationIndex_ == 0)
            {
                std::filesystem::remove_all(animationDirectory);
            }
            writeGeometryLibrary(animationDirectory / "geometry.vtkhdf", geometries_);

            const auto stateDirectory = std::filesystem::path(outputDirectory_) / "state";
            std::filesystem::path initializationDirectory;
            while (true)
            {
                std::ostringstream directoryName;
                directoryName << "init_" << std::setfill('0') << std::setw(6) << initializationIndex
                              << "_step_" << std::setw(12) << stepIndex_;
                initializationDirectory = stateDirectory / directoryName.str();
                if (!std::filesystem::exists(initializationDirectory))
                {
                    break;
                }
                ++initializationIndex;
            }

            stateOutputDetail::writeStateDirectory(
                initializationDirectory, [&](const std::filesystem::path& directory)
                {
                    writeStateModel(
                        directory / "model", particleMaterials_, bondMaterials_, linearContactMaterials_,
                        levelSetContactMaterials_, geometries_, spheres_, levelSetParticles_,
                        sphereSphereInteractions_.bonds(), sphereLevelSetInteractions_.bonds(),
                        levelSetLevelSetInteractions_.bonds(), minimumBoundary_, maximumBoundary_, gravity_,
                        stepIndex_, time_, timeStep_, periodicAxes_);
                });
            stateInitializationDirectory_ = std::move(initializationDirectory);
#endif
            initializationIndex_ = initializationIndex;
            state_ = SolverState::Stepping;
        }
        catch (...)
        {
            state_ = SolverState::Configurating;
            throw;
        }
    }

    void Solver::finalize()
    {
        if (state_ != SolverState::Finalizing)
        {
            throw std::logic_error("Solver::finalize() requires SolverState::Finalizing.");
        }

        try
        {
            const cudaStream_t stream = cudaStreamPerThread;
            switch (executionMode_)
            {
            case ExecutionMode::Cpu:
                break;
            case ExecutionMode::Gpu:
                spheres_.download(stream);
                sphereSphereInteractions_.download(stream);
                sphereLevelSetInteractions_.download(stream);
                levelSetParticles_.download(stream);
                levelSetLevelSetInteractions_.download(stream);
                break;
            case ExecutionMode::Hybrid:
                spheres_.download(stream);
                sphereSphereInteractions_.download(stream);
                sphereLevelSetInteractions_.download(stream);
                break;
            }
            state_ = outputRetryPending_ ? SolverState::OutputPending : SolverState::Configurating;
        }
        catch (...)
        {
            state_ = SolverState::Finalizing;
            throw;
        }
    }

    void Solver::run()
    {
        if (state_ == SolverState::Configurating && stepIndex_ >= totalSteps_)
        {
            return;
        }
        const bool retryingOutput = state_ == SolverState::OutputPending;
        if (!retryingOutput)
        {
            initialize();
            initializeParticleLoads();
        }

        bool completedStepPending = retryingOutput || stepIndex_ == 0;
        while (completedStepPending || stepIndex_ < totalSteps_)
        {
            if (!completedStepPending)
            {
                step();
            }
            completedStepPending = false;

#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
            // The output intervals have positive defaults and their setters enforce positive values.
            const bool stateOutputDue = stepIndex_ % stateOutputIntervalSteps_ == 0;
            const bool animationOutputDue = stepIndex_ % animationOutputIntervalSteps_ == 0;

            try
            {
                bool animationCanReuseHostRows = false;
                if (stateOutputDue)
                {
                    if (animationOutputDue && state_ == SolverState::Stepping &&
                        executionMode_ != ExecutionMode::Cpu)
                    {
                        std::ostringstream directoryName;
                        directoryName << "step_" << std::setfill('0') << std::setw(12) << stepIndex_;
                        // Writing an existing snapshot skips its download.
                        animationCanReuseHostRows =
                            !std::filesystem::exists(stateInitializationDirectory_ / directoryName.str());
                    }
                    writeState();
                }

                if (animationOutputDue)
                {
                    if (animationCanReuseHostRows)
                    {
                        std::ostringstream frameName;
                        frameName << "frame_step_" << std::setfill('0') << std::setw(12) << stepIndex_ << ".vtkhdf";
                        const auto framePath = std::filesystem::path(outputDirectory_) / "animation" / frameName.str();
                        if (!std::filesystem::exists(framePath))
                        {
                            fundem::writeAnimationFrame(
                                framePath, spheres_, levelSetParticles_, sphereSphereInteractions_,
                                sphereLevelSetInteractions_, levelSetLevelSetInteractions_, stepIndex_, time_,
                                timeStep_, animationOutputFields_);
                        }
                    }
                    else
                    {
                        writeAnimationFrame();
                    }
                }
            }
            catch (...)
            {
                if (state_ == SolverState::OutputPending)
                {
                    throw;
                }
                outputRetryPending_ = true;
                state_ = SolverState::Finalizing;
                std::string finalizationError;
                try
                {
                    finalize();
                }
                catch (const std::exception& error)
                {
                    finalizationError = error.what();
                }
                if (state_ == SolverState::Finalizing)
                {
                    std::throw_with_nested(std::runtime_error(
                        "Finalization failed after a solver output error: " + finalizationError));
                }
                throw;
            }

            if (state_ == SolverState::OutputPending)
            {
                outputRetryPending_ = false;
                if (stepIndex_ >= totalSteps_)
                {
                    state_ = SolverState::Configurating;
                    return;
                }
                state_ = SolverState::Stepping;
            }
#endif
        }

        state_ = SolverState::Finalizing;
        finalize();
    }

    void Solver::step()
    {
        if (state_ != SolverState::Stepping)
        {
            throw std::logic_error("Solver::step() requires SolverState::Stepping.");
        }

        const Real halfTimeStep = 0.5 * timeStep_;
        const std::size_t previousStep = stepIndex_;
        const Real previousTime = time_;
        const cudaStream_t stream = cudaStreamPerThread;
        try
        {
            switch (executionMode_)
            {
            case ExecutionMode::Cpu:
                launchIntegrateVelocitiesCpu(halfTimeStep);
                launchIntegratePosesCpu(timeStep_);
                ++stepIndex_;
                time_ += timeStep_;
                updateParticleGridCellMappingsCpu();
                updateParticleLoadsCpu(timeStep_);
                launchIntegrateVelocitiesCpu(halfTimeStep);
                break;
            case ExecutionMode::Gpu:
                launchIntegrateVelocitiesGpu(halfTimeStep, stream);
                launchIntegratePosesGpu(timeStep_, stream);
                ++stepIndex_;
                time_ += timeStep_;
                updateParticleGridCellMappingsGpu(stream);
                updateParticleLoadsGpu(timeStep_, stream);
                launchIntegrateVelocitiesGpu(halfTimeStep, stream);
                break;
            case ExecutionMode::Hybrid:
                launchIntegrateVelocitiesHybrid(halfTimeStep, stream);
                launchIntegratePosesHybrid(timeStep_, stream);
                ++stepIndex_;
                time_ += timeStep_;
                updateParticleGridCellMappingsHybrid(stream);
                updateParticleLoadsHybrid(timeStep_, stream);
                launchIntegrateVelocitiesHybrid(halfTimeStep, stream);
                break;
            }

            if (executionMode_ != ExecutionMode::Cpu)
            {
                throwOnCudaError(cudaStreamSynchronize(stream));
            }
        }
        catch (...)
        {
            if (executionMode_ != ExecutionMode::Cpu)
            {
                cudaStreamSynchronize(stream);
            }
            stepIndex_ = previousStep;
            time_ = previousTime;
            throw;
        }
    }

    void Solver::writeState()
    {
#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
        if (stateInitializationDirectory_.empty())
        {
            throw std::logic_error("Solver::writeState() requires a successfully initialized model.");
        }

        std::ostringstream directoryName;
        directoryName << "step_" << std::setfill('0') << std::setw(12) << stepIndex_;
        const auto stepDirectory = stateInitializationDirectory_ / directoryName.str();
        if (std::filesystem::exists(stepDirectory))
        {
            return;
        }

        if (state_ == SolverState::Stepping && executionMode_ != ExecutionMode::Cpu)
        {
            const cudaStream_t stream = cudaStreamPerThread;
            spheres_.download(stream);
            sphereSphereInteractions_.contactRanges().download(stream);
            sphereSphereInteractions_.contacts().download(stream);
            sphereSphereInteractions_.bonds().download(stream);
            sphereLevelSetInteractions_.contactRanges().download(stream);
            sphereLevelSetInteractions_.contacts().download(stream);
            sphereLevelSetInteractions_.bonds().download(stream);
            if (executionMode_ == ExecutionMode::Gpu)
            {
                levelSetParticles_.download(stream);
                levelSetLevelSetInteractions_.nodeContactRanges().download(stream);
                levelSetLevelSetInteractions_.contacts().download(stream);
                levelSetLevelSetInteractions_.bonds().download(stream);
            }
        }

        writeStateSnapshot(
            stepDirectory, spheres_, levelSetParticles_, sphereSphereInteractions_, sphereLevelSetInteractions_,
            levelSetLevelSetInteractions_, stepIndex_, time_, timeStep_);
#else
        throw std::logic_error("Solver::writeState() requires HDF5 output support.");
#endif
    }

    void Solver::writeAnimationFrame()
    {
#if defined(FUNDEMGAMMA_SOLVER_HAS_HDF5)
        if (initializationIndex_ == 0)
        {
            throw std::logic_error("Solver::writeAnimationFrame() requires a successfully initialized model.");
        }

        const auto animationDirectory = std::filesystem::path(outputDirectory_) / "animation";
        std::ostringstream frameName;
        frameName << "frame_step_" << std::setfill('0') << std::setw(12) << stepIndex_ << ".vtkhdf";
        const auto framePath = animationDirectory / frameName.str();
        if (std::filesystem::exists(framePath))
        {
            return;
        }

        if (state_ == SolverState::Stepping && executionMode_ != ExecutionMode::Cpu)
        {
            const cudaStream_t stream = cudaStreamPerThread;
            spheres_.download(stream);
            sphereSphereInteractions_.contactRanges().download(stream);
            sphereSphereInteractions_.contacts().download(stream);
            sphereSphereInteractions_.bonds().download(stream);
            sphereLevelSetInteractions_.contactRanges().download(stream);
            sphereLevelSetInteractions_.contacts().download(stream);
            sphereLevelSetInteractions_.bonds().download(stream);
            if (executionMode_ == ExecutionMode::Gpu)
            {
                levelSetParticles_.download(stream);
                levelSetLevelSetInteractions_.nodeContactRanges().download(stream);
                levelSetLevelSetInteractions_.contacts().download(stream);
                levelSetLevelSetInteractions_.bonds().download(stream);
            }
        }

        fundem::writeAnimationFrame(
            framePath, spheres_, levelSetParticles_, sphereSphereInteractions_, sphereLevelSetInteractions_,
            levelSetLevelSetInteractions_, stepIndex_, time_, timeStep_, animationOutputFields_);
#else
        throw std::logic_error("Solver::writeAnimationFrame() requires HDF5 output support.");
#endif
    }

    void Solver::initializeParticleLoads()
    {
        const cudaStream_t stream = cudaStreamPerThread;
        try
        {
            switch (executionMode_)
            {
            case ExecutionMode::Cpu:
                updateParticleGridCellMappingsCpu();
                updateParticleLoadsCpu(0);
                break;
            case ExecutionMode::Gpu:
                updateParticleGridCellMappingsGpu(stream);
                updateParticleLoadsGpu(0, stream);
                break;
            case ExecutionMode::Hybrid:
                updateParticleGridCellMappingsHybrid(stream);
                updateParticleLoadsHybrid(0, stream);
                break;
            }

            if (executionMode_ != ExecutionMode::Cpu)
            {
                throwOnCudaError(cudaStreamSynchronize(stream));
            }
        }
        catch (...)
        {
            if (executionMode_ != ExecutionMode::Cpu)
            {
                cudaStreamSynchronize(stream);
            }
            throw;
        }
    }

    void Solver::applyPrescribedMotionCpu(
        const HostParticleMotion<Sphere>&,
        const HostParticleMotion<LevelSetParticle>&,
        std::size_t)
    {
    }

    void Solver::applyPrescribedMotionGpu(
        const DeviceParticleMotion<SphereStorage>&,
        const DeviceParticleMotion<LevelSetParticleStorage>&,
        std::size_t,
        cudaStream_t)
    {
    }

    void Solver::applyPrescribedMotionHybrid(
        const DeviceParticleMotion<SphereStorage>& sphereMotion,
        const HostParticleMotion<LevelSetParticle>& levelSetParticleMotion,
        std::size_t evaluationStep,
        cudaStream_t stream)
    {
        applyPrescribedMotionCpu({}, levelSetParticleMotion, evaluationStep);
        applyPrescribedMotionGpu(sphereMotion, {}, evaluationStep, stream);
    }

    void Solver::applyExternalLoadsGpu(
        const DeviceParticleStates<SphereStorage>&,
        const DeviceParticleStates<LevelSetParticleStorage>&,
        const SphereRelatedInteractionStorage&,
        const SphereRelatedInteractionStorage&,
        const LevelSetInteractionStorage&,
        std::size_t,
        cudaStream_t)
    {
    }

    void Solver::applyExternalLoadsCpu(
        const HostParticleStates<Sphere>&,
        const HostParticleStates<LevelSetParticle>&,
        const SphereRelatedInteractionStorage&,
        const SphereRelatedInteractionStorage&,
        const LevelSetInteractionStorage&,
        std::size_t)
    {
    }

    void Solver::applyExternalLoadsHybrid(
        const DeviceParticleStates<SphereStorage>& sphereStates,
        const HostParticleStates<LevelSetParticle>& levelSetParticleStates,
        const SphereRelatedInteractionStorage& sphereSphereInteractions,
        const SphereRelatedInteractionStorage& sphereLevelSetInteractions,
        const LevelSetInteractionStorage::ConstHostView&,
        std::size_t evaluationStep,
        cudaStream_t stream)
    {
        applyExternalLoadsCpu(
            HostParticleStates<Sphere>{}, levelSetParticleStates, sphereSphereInteractions,
            sphereLevelSetInteractions, levelSetLevelSetInteractions_, evaluationStep);
        applyExternalLoadsGpu(
            sphereStates, DeviceParticleStates<LevelSetParticleStorage>{}, sphereSphereInteractions,
            sphereLevelSetInteractions, levelSetLevelSetInteractions_, evaluationStep, stream);
    }
} // namespace fundem
