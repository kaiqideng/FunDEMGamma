/// @file SPHDEMSolver.cpp
#include "sph/solver/SPHDEMSolver.h"

#include "sph/output/SPHOutput.h"
#include "sph/wall/SPHWallNormals.h"
#include "sph/wall/sphWallSampling.h"

#if defined(FUNDEMGAMMA_HAS_HDF5)
#include "sph/output/SPHAnimationScene.h"
#include "data/FastStart.h"
#endif

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fundem
{
    void SPHDEMSolver::initialize()
    {
        requireHealthyCoupling();
        if (state() == DEMSolverState::Configurating)
        {
#if FUNDEMGAMMA_SPH_HAS_GPU
            // A failed DEM initialization can unlock execution after a native SPH restore succeeded.
            if (backend_.isInitialized() && backend_.isGpu() != (executionMode() == DEMExecutionMode::Gpu))
            {
                throw std::logic_error("Cannot switch CPU/GPU execution after SPH initialization.");
            }
#endif
            if (executionMode() == DEMExecutionMode::Gpu)
            {
#if FUNDEMGAMMA_SPH_HAS_GPU
                SPHBackend::validateGpuDevice();
#else
                throw std::logic_error("SPH GPU execution requires a build with FUNDEMGAMMA_ENABLE_SPH_GPU=ON.");
#endif
            }
            else if (executionMode() != DEMExecutionMode::Cpu)
            {
                throw std::logic_error("SPH coupling does not support Hybrid execution.");
            }
            else if (!backend_.isInitialized() && cpuThreadCount_ == 0)
            {
                // Establish the default DEM thread count before the first initialization locks execution.
#ifdef _OPENMP
                DEMSolver::setExecutionCpu(omp_get_max_threads());
#else
                DEMSolver::setExecutionCpu(1);
#endif
            }
            if (stagedFastStart_)
            {
                restoreCoupling();
            }
            if (!backend_.isInitialized() && (!fluidConfig_ || (fluidInputs_.empty() && jets_.empty())))
            {
                throw std::invalid_argument("Configure the fluid and add particles or a jet before initializing SPH coupling.");
            }
            validateWallBindings();
        }
        DEMSolver::initialize();
        if (runActive_ && stepIndex() == 0 && backend_.isInitialized())
        {
            writeRunOutput();
        }
    }

    void SPHDEMSolver::run()
    {
        runActive_ = true;
        try
        {
            DEMSolver::run();
        }
        catch (...)
        {
            runActive_ = false;
            throw;
        }
        runActive_ = false;
#if defined(FUNDEMGAMMA_HAS_HDF5)
        if (backend_.isInitialized())
        {
            writeSPHAnimationScene(std::filesystem::path(outputDirectory()) / "visualization");
        }
#endif
    }

    const SPHCouplingResult& SPHDEMSolver::result() const
    {
        return backend_.result();
    }

    void SPHDEMSolver::setExecutionCpu(int cpuThreadCount)
    {
        DEMSolver::setExecutionCpu(cpuThreadCount);
        cpuThreadCount_ = cpuThreadCount;
    }

    void SPHDEMSolver::setFluidConfig(const FluidConfig& config)
    {
        requireConfigurableCoupling();
        fluidConfig_ = config;
    }

    std::size_t SPHDEMSolver::add(const FluidParticleInput& particle)
    {
        requireConfigurableCoupling();
        fluidInputs_.push_back(particle);
        return fluidInputs_.size() - 1;
    }

    std::size_t SPHDEMSolver::add(const FluidJet& jet)
    {
        requireConfigurableCoupling();
        jets_.push_back(jet);
        return jets_.size() - 1;
    }

    void SPHDEMSolver::setWallSampling(const Vec3& latticeOrigin, Real spacing)
    {
        requireConfigurableCoupling();
        if (!isFinite(spacing) || spacing <= 0 || !isFinite(latticeOrigin))
        {
            throw std::invalid_argument("SPH wall sampling requires finite positive spacing and a finite origin.");
        }
        wallSpacing_ = spacing;
        wallLatticeOrigin_ = latticeOrigin;
    }

    std::size_t SPHDEMSolver::bindLevelSetWall(std::size_t levelSetRow, bool prescribedMotion)
    {
        requireConfigurableCoupling();
        if (levelSetRow >= levelSetParticles().size())
        {
            throw std::out_of_range("An SPH wall must bind to an existing DEM level-set row.");
        }
        if (std::any_of(wallBindings_.begin(),
                        wallBindings_.end(),
                        [levelSetRow](const SPHFastStartBinding& binding)
                        {
                            return binding.levelSetRow_ == levelSetRow;
                        }))
        {
            throw std::invalid_argument("The DEM level-set row is already bound as an SPH wall.");
        }
        const auto& body = levelSetParticles().host(levelSetRow);
        const bool moving = prescribedMotion || body.inverseMass() != 0 ||
                            body.velocity() != Vec3{} || body.angularVelocity() != Vec3{};
        wallBindings_.push_back({levelSetRow, body.geometryIndex(), moving});
        return wallBindings_.size() - 1;
    }

    void SPHDEMSolver::setGravity(const Vec3& worldGravity)
    {
        requireHealthyCoupling();
        if ((backend_.isInitialized() || stagedFastStart_) && worldGravity != gravity())
        {
            throw std::logic_error("Gravity is fixed after SPH initialization.");
        }
        DEMSolver::setGravity(worldGravity);
    }

    void SPHDEMSolver::setWallLoadOutputEnabled(bool enabled)
    {
        if (stagedFastStart_)
        {
            stagedFastStart_->wallLoadOutputEnabled_ = enabled;
            return;
        }
        requireConfigurableCoupling();
        wallLoadOutputEnabled_ = enabled;
    }

    std::string_view SPHDEMSolver::fastStartExtensionKind() const noexcept
    {
        return "sph";
    }

    void SPHDEMSolver::readFastStartExtension(const FastStartFile& file, const FastStartData& DEMData)
    {
#if defined(FUNDEMGAMMA_HAS_HDF5)
        requireConfigurableCoupling();
        if (fluidConfig_ || !fluidInputs_.empty() || !jets_.empty() || !wallBindings_.empty())
        {
            throw std::logic_error("Load a coupled fast-start file before configuring a fluid or binding DEM walls.");
        }

        SPHFastStartData data;
        readSPHFastStart(data, file);
        SPHBackend::validateFastStart(data.backend_);

        const auto ownerCount = data.wallBindings_.size();
        if (data.previousWallMotions_.size() != ownerCount || data.backend_.initialWallMotions_.size() != ownerCount ||
            data.previousDEMTime_ != DEMData.time_ || data.backend_.gravity_ != DEMData.gravity_ ||
            data.backend_.published_.DEMEndpointTime_ > DEMData.time_ ||
            (data.backend_.pending_ && data.backend_.pending_->endTime_ <= DEMData.time_) ||
            data.cpuThreadCount_ < 0 || !isFinite(data.wallLatticeOrigin_) ||
            (!data.wallBindings_.empty() && !data.wallSpacing_) ||
            (data.wallSpacing_ && (!isFinite(*data.wallSpacing_) || *data.wallSpacing_ <= 0)))
        {
            throw std::invalid_argument("The coupled fast-start metadata does not match its DEM endpoint.");
        }

        std::vector<bool> boundRows(DEMData.levelSetParticles_.size());
        for (std::size_t index = 0; index < ownerCount; ++index)
        {
            const auto& binding = data.wallBindings_[index];
            const auto& motion = data.previousWallMotions_[index];
            if (binding.levelSetRow_ >= boundRows.size() || boundRows[binding.levelSetRow_] ||
                binding.geometryIndex_ != DEMData.levelSetParticles_[binding.levelSetRow_].geometryIndex() ||
                (!binding.moving_ && DEMData.levelSetParticles_[binding.levelSetRow_].inverseMass() != 0))
            {
                throw std::invalid_argument("The coupled fast-start wall bindings do not match the saved DEM model.");
            }
            boundRows[binding.levelSetRow_] = true;

            const Real orientationNorm = normSquared(motion.orientation_);
            if (!isFinite(motion.position_) || !isFinite(orientationNorm) || std::abs(orientationNorm - 1) > 1e-8 ||
                !isFinite(motion.linearVelocity_) || !isFinite(motion.angularVelocity_) ||
                !isFinite(motion.linearAcceleration_) || !isFinite(motion.angularAcceleration_))
            {
                throw std::invalid_argument("The coupled fast-start wall history contains invalid motion.");
            }
        }
        for (const auto& sample : data.backend_.wallSamples_)
        {
            if (sample.ownerIndex_ >= ownerCount || sample.moving_ != data.wallBindings_[sample.ownerIndex_].moving_)
            {
                throw std::invalid_argument("A coupled fast-start sample does not match its saved DEM wall binding.");
            }
        }

        // Keep the fluid phase and wall loads relative to the new DEM time origin.
        const Real savedDEMTime = data.previousDEMTime_;
        auto& published = data.backend_.published_;
        published.DEMEndpointTime_ -= savedDEMTime;
        published.acceptedTime_ -= savedDEMTime;
        published.positionCommitTime_ -= savedDEMTime;
        for (auto& load : published.wallLoads_)
        {
            load.sampleTime_ -= savedDEMTime;
            load.wallMotionTime_ -= savedDEMTime;
        }
        if (data.backend_.pending_)
        {
            auto& step = *data.backend_.pending_;
            step.startTime_ = published.acceptedTime_;
            step.endTime_ = step.startTime_ + step.dt_;
        }
        data.previousDEMTime_ = 0;
        stagedFastStart_.emplace(std::move(data));
#else
        (void)file;
        (void)DEMData;
        throw std::logic_error("Reading coupled fast-start files requires HDF5 support.");
#endif
    }

    void SPHDEMSolver::writeFastStartExtension(const FastStartFile& file) const
    {
#if defined(FUNDEMGAMMA_HAS_HDF5)
        requireHealthyCoupling();
        SPHFastStartData data;
        backend_.captureFastStart(data.backend_);
        data.wallBindings_ = wallBindings_;
        data.previousWallMotions_ = previousWallMotions_;
#if FUNDEMGAMMA_SPH_HAS_GPU
        if (backend_.isGpu())
        {
            // A checkpoint between exchanges must retain the last accepted endpoint.
            backend_.downloadWallMotions(data.previousWallMotions_);
        }
#endif
        data.previousDEMTime_ = previousDEMTime_;
        data.wallSpacing_ = wallSpacing_;
        data.wallLatticeOrigin_ = wallLatticeOrigin_;
        data.wallLoadOutputEnabled_ = wallLoadOutputEnabled_;
        data.cpuThreadCount_ = cpuThreadCount_;
        writeSPHFastStart(file, data);
#else
        (void)file;
        throw std::logic_error("Writing coupled fast-start files requires HDF5 support.");
#endif
    }

    void SPHDEMSolver::restoreCoupling()
    {
        auto& data = *stagedFastStart_;
#if FUNDEMGAMMA_SPH_HAS_GPU
        if (executionMode() == DEMExecutionMode::Gpu)
        {
            backend_.restoreFastStartGpu(data);
        }
        else
#endif
        {
            const int threadCount = cpuThreadCount_ == 0 ? data.cpuThreadCount_ : cpuThreadCount_;
            backend_.restoreValidatedFastStartCpu(data.backend_, threadCount);
            cpuThreadCount_ = threadCount;
        }
        wallBindings_.swap(data.wallBindings_);
        previousWallMotions_.swap(data.previousWallMotions_);
        previousDEMTime_ = data.previousDEMTime_;
        wallSpacing_ = data.wallSpacing_;
        wallLatticeOrigin_ = data.wallLatticeOrigin_;
        wallLoadOutputEnabled_ = data.wallLoadOutputEnabled_;
        stagedFastStart_.reset();
    }

#if FUNDEMGAMMA_HAS_CUDA
    void SPHDEMSolver::advanceGpuSteps(std::size_t targetStepIndex, const std::function<bool()>& shouldYield)
    {
        while (stepIndex() < targetStepIndex && (!shouldYield || !shouldYield()))
        {
            step();
        }
    }
#endif

    void SPHDEMSolver::step()
    {
        requireHealthyCoupling();
        try
        {
            DEMSolver::step();
        }
        catch (...)
        {
            couplingFailed_ = couplingFailed_ || state() == DEMSolverState::Stepping;
            throw;
        }
        if (runActive_)
        {
            writeRunOutput();
        }
    }

    void SPHDEMSolver::writeRunOutput()
    {
        try
        {
#if defined(FUNDEMGAMMA_HAS_HDF5)
            // The native setter guarantees a nonzero animation interval.
            if (stepIndex() % animationOutputIntervalSteps() == 0)
            {
                const auto path = std::filesystem::path(outputDirectory()) /
                                  "visualization" / "sph" / animationFrameName(stepIndex());
                writeSPHAnimationFrame(path, backend_.result(), stepIndex(), time());
            }
#endif
            if (wallLoadOutputEnabled_)
            {
                const auto& loads = backend_.wallLoads();
                if (loads.empty() && stepIndex() != 0)
                {
                    return;
                }
                writeSPHWallLoads(
                    std::filesystem::path(outputDirectory()) / "time_series" / "wall_loads.csv",
                    loads, wallBindings_, stepIndex(), time());
            }
        }
        catch (...)
        {
            finalize();
            throw;
        }
    }

    Real SPHDEMSolver::couplingIntervalDuration()
    {
        const Real DEMTime = time();
        const Real duration = DEMTime - previousDEMTime_;
        if (!isFinite(duration) || duration < 0)
        {
            throw std::logic_error("SPH coupling requires a finite nondecreasing DEM clock.");
        }
        if (duration == 0)
        {
            // Reinitializing at the same endpoint must preserve the open wall interval.
            return 0;
        }
        previousDEMTime_ = DEMTime;

        // Keep the native fluid state untouched until the last complete DEM step within the acoustic limit.
        if (acousticLimit_ == 0)
        {
            acousticLimit_ = backend_.acousticTimeStep();
        }
        const Real startTime = backend_.acceptedTime();
        const Real elapsed = DEMTime - startTime;
        const Real roundoff = 8 * std::numeric_limits<Real>::epsilon() *
                              std::max({std::abs(DEMTime), std::abs(startTime), acousticLimit_});
        // The solver requires a positive DEM time step. A pre-existing prepared step keeps its original end.
        const Real wholeSteps = std::floor((acousticLimit_ + roundoff) / timeStep());
        const Real exchangeInterval = backend_.preparedAcousticTimeStep()
                                          ? acousticLimit_
                                          : std::max(Real{1}, wholeSteps) * timeStep();
        return elapsed + roundoff < exchangeInterval ? 0 : elapsed;
    }

    void SPHDEMSolver::initializeCoupling()
    {
        // Shape queries depend only on the shared SDF. Enclosure membership and poses belong to each wall.
        std::unordered_map<int, std::size_t> firstOwnerByGeometry;
        std::vector<std::optional<SPHWallNormalShape>> normalShapes;
        std::vector<bool> movingWalls;
        normalShapes.reserve(wallBindings_.size());
        movingWalls.reserve(wallBindings_.size());
        for (const auto& binding : wallBindings_)
        {
            movingWalls.push_back(binding.moving_);
            const auto [firstOwner, inserted] =
                firstOwnerByGeometry.try_emplace(binding.geometryIndex_, normalShapes.size());
            normalShapes.push_back(inserted ? findSPHWallBox(geometries(), binding.geometryIndex_)
                                            : normalShapes[firstOwner->second]);
        }
        connectSPHWallBoxes(normalShapes, currentWallMotions_, movingWalls);

        // SPHinXsys pads its input domain by four reference fluid spacings.
        const auto fluidProperties = fluidInputs_.empty() ? fluidConfig_->defaultProperties_ :
            fluidInputs_.front().properties_.value_or(fluidConfig_->defaultProperties_);
        const Vec3 sphinxsysLatticeOrigin = fluidConfig_->domainMinimum_ - Vec3{4 * fluidProperties.spacing_};
        std::unordered_map<int, std::pair<Vec3, Vec3>> boundsByGeometry;
        std::vector<WallSample> samples;
        for (std::size_t owner = 0; owner < wallBindings_.size(); ++owner)
        {
            const auto& binding = wallBindings_[owner];
            const auto [bounds, inserted] = boundsByGeometry.try_emplace(binding.geometryIndex_);
            auto& [localMinimum, localMaximum] = bounds->second;
            if (inserted)
            {
                findWallInteriorBounds(localMinimum, localMaximum, geometries(), binding.geometryIndex_);
            }
            sampleLevelSetWall(
                samples, geometries(), currentWallMotions_[owner], wallLatticeOrigin_,
                localMinimum, localMaximum, binding.geometryIndex_, *wallSpacing_, owner, movingWalls[owner],
                normalShapes[owner] ? &*normalShapes[owner] : nullptr, &sphinxsysLatticeOrigin);
        }
#if FUNDEMGAMMA_SPH_HAS_GPU
        if (executionMode() == DEMExecutionMode::Gpu)
        {
            backend_.initializeGpu(*fluidConfig_, fluidInputs_, samples, currentWallMotions_, gravity(),
                                   wallBindings_, jets_, time());
        }
        else
#endif
        {
            backend_.initialize(*fluidConfig_, fluidInputs_, samples, currentWallMotions_, gravity(),
                                time(), cpuThreadCount_, jets_);
        }
        previousWallMotions_.swap(currentWallMotions_);
        previousDEMTime_ = time();
        fluidConfig_.reset();
        std::vector<FluidParticleInput>{}.swap(fluidInputs_);
        std::vector<FluidJet>{}.swap(jets_);
    }

    void SPHDEMSolver::captureWallInterval(const DEMParticleStatesHost<LevelSetParticle>& states, Real duration)
    {
        Real previousDuration = 0;
        if (duration > 0 && !backend_.wallLoads().empty())
        {
            const auto& previousLoad = backend_.wallLoads().front();
            previousDuration = previousLoad.sampleTime_ - previousLoad.wallMotionTime_;
        }
        currentWallMotions_.resize(wallBindings_.size());
        for (std::size_t owner = 0; owner < wallBindings_.size(); ++owner)
        {
            const auto& binding = wallBindings_[owner];
            const auto row = states[binding.levelSetRow_];
            WallMotion motion{row.position_, row.orientation_, row.velocity_, row.angularVelocity_};
            if (duration > 0 && binding.moving_)
            {
                computeWallIntervalMotion(motion, previousWallMotions_[owner], duration, previousDuration);
            }
            currentWallMotions_[owner] = motion;
        }
    }

    void SPHDEMSolver::advanceFluid(Real duration)
    {
        const Real DEMTime = time();
        const Real startTime = backend_.acceptedTime();
        Real substepStart = startTime;
        const bool gpu = executionMode() == DEMExecutionMode::Gpu;
        std::vector<WallMotion> sampledMotions;
        std::vector<WallLoad> averageLoads;
        while (substepStart < DEMTime)
        {
            // The coupling window has positive duration and ends at this DEM endpoint.
            // Device wall histories and substep impulses stay in the GPU backend.
            if (!gpu)
            {
                // Reuse one allocation across acoustic substeps and interpolate from the original endpoint.
                sampledMotions = currentWallMotions_;
                const Real fraction = (substepStart - startTime) / duration;
                for (std::size_t owner = 0; owner < wallBindings_.size(); ++owner)
                {
                    if (wallBindings_[owner].moving_)
                    {
                        interpolateWallPose(sampledMotions[owner], previousWallMotions_[owner], fraction);
                    }
                }
            }
            // Only the first substep can reuse the exchange estimate. Subsequent limits are
            // evaluated in prepareStep after updating any new-window forces.
            const Real substepEnd = backend_.advanceCouplingStep(
                sampledMotions, DEMTime, std::exchange(acousticLimit_, Real{0}), timeStep(), startTime);
            if (substepStart == startTime && substepEnd == DEMTime)
            {
                return;
            }

            if (!gpu)
            {
                const auto& loads = backend_.wallLoads();
                if (substepStart == startTime)
                {
                    averageLoads.resize(loads.size());
                    for (std::size_t owner = 0; owner < loads.size(); ++owner)
                    {
                        averageLoads[owner].torqueCenter_ = loads[owner].torqueCenter_;
                        averageLoads[owner].wallMotionTime_ = startTime;
                        averageLoads[owner].sampleTime_ = DEMTime;
                    }
                }
                // Sum each impulse about one reference point before applying it at the DEM center.
                const Real weight = (substepEnd - substepStart) / duration;
                for (std::size_t owner = 0; owner < loads.size(); ++owner)
                {
                    const auto& load = loads[owner];
                    auto& average = averageLoads[owner];
                    average.force_ += weight * load.force_;
                    average.torque_ +=
                        weight * (load.torque_ + cross(load.torqueCenter_ - average.torqueCenter_, load.force_));
                }
            }
            substepStart = substepEnd;
        }
        if (!gpu)
        {
            backend_.publishCouplingLoads(averageLoads);
        }
    }

    void SPHDEMSolver::requireHealthyCoupling() const
    {
        if (couplingFailed_)
        {
            throw std::logic_error("The coupled state is partially advanced. Rebuild the DEM and SPH model.");
        }
    }

    void SPHDEMSolver::requireConfigurableCoupling() const
    {
        requireHealthyCoupling();
        if (state() != DEMSolverState::Configurating || backend_.isInitialized() || stagedFastStart_)
        {
            throw std::logic_error("Configure fluid inputs and wall bindings before SPH initialization.");
        }
    }

    void SPHDEMSolver::validateWallBindings() const
    {
        if (!wallBindings_.empty() && !wallSpacing_)
        {
            throw std::invalid_argument("Set the SPH wall sampling spacing before initializing bound walls.");
        }
        for (const auto& binding : wallBindings_)
        {
            if (binding.levelSetRow_ >= levelSetParticles().size() ||
                levelSetParticles().host(binding.levelSetRow_).geometryIndex() != binding.geometryIndex_)
            {
                throw std::invalid_argument("An SPH wall binding no longer matches its native level-set geometry.");
            }
            if (binding.geometryIndex_ < 0 || static_cast<std::size_t>(binding.geometryIndex_) >= geometries().size())
            {
                throw std::invalid_argument("An SPH wall binding references an invalid level-set geometry.");
            }
        }
    }
} // namespace fundem
