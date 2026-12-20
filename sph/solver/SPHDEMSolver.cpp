/// @file SPHDEMSolver.cpp
#include "sph/solver/SPHDEMSolver.h"

#include "sph/output/SPHOutput.h"
#include "sph/wall/SPHWallNormals.h"
#include "sph/wall/sphWallSampling.h"

#if defined(FUNDEMGAMMA_SPH_HAS_HDF5)
#include "sph/output/SPHAnimationScene.h"
#include "data/FastStart.h"
#endif

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fundem
{
    namespace
    {
        /// Interpolates unit orientations along the shorter quaternion arc.
        Quaternion interpolateWallOrientation(const Quaternion& first, const Quaternion& second, Real fraction) noexcept
        {
            if (first == second)
            {
                return first;
            }
            const Quaternion alignedSecond = dot(first, second) < 0 ? -second : second;
            const Quaternion interpolated = (1 - fraction) * first + fraction * alignedSecond;
            // Unit endpoints in the same hemisphere have a nonzero convex combination.
            return interpolated / std::sqrt(normSquared(interpolated));
        }
    } // namespace

    void SPHDEMSolver::initialize()
    {
        requireHealthyCoupling();
        if (state() == DEMSolverState::Configurating)
        {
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
        if (state() == DEMSolverState::Configurating && !cpuExecutionSelected_)
        {
            // Establish CPU execution before native initialization locks the execution settings.
#ifdef _OPENMP
            DEMSolver::setExecutionCpu(omp_get_max_threads());
#else
            DEMSolver::setExecutionCpu(1);
#endif
            cpuExecutionSelected_ = true;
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
#if defined(FUNDEMGAMMA_SPH_HAS_HDF5)
        if (backend_.isInitialized())
        {
            writeSPHAnimationScene(std::filesystem::path(outputDirectory()) / "animation");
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
        cpuExecutionSelected_ = true;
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
#if defined(FUNDEMGAMMA_SPH_HAS_HDF5)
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
#if defined(FUNDEMGAMMA_SPH_HAS_HDF5)
        requireHealthyCoupling();
        SPHFastStartData data;
        backend_.captureFastStart(data.backend_);
        data.wallBindings_ = wallBindings_;
        data.previousWallMotions_ = previousWallMotions_;
        data.previousDEMTime_ = previousDEMTime_.value();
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
        const int threadCount = cpuThreadCount_ == 0 ? data.cpuThreadCount_ : cpuThreadCount_;
        backend_.restoreFastStart(data.backend_, threadCount);
        cpuThreadCount_ = threadCount;
        fluidConfig_ = data.backend_.config_;
        wallBindings_.swap(data.wallBindings_);
        previousWallMotions_.swap(data.previousWallMotions_);
        previousDEMTime_ = data.previousDEMTime_;
        wallSpacing_ = data.wallSpacing_;
        wallLatticeOrigin_ = data.wallLatticeOrigin_;
        wallLoadOutputEnabled_ = data.wallLoadOutputEnabled_;
        stagedFastStart_.reset();
    }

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
#if defined(FUNDEMGAMMA_SPH_HAS_HDF5)
            // The native setter guarantees a nonzero animation interval.
            if (stepIndex() % animationOutputIntervalSteps() == 0)
            {
                const auto path = std::filesystem::path(outputDirectory()) /
                                  "animation" / "fluid" / sphAnimationFrameName(stepIndex());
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
                std::vector<std::size_t> levelSetRows;
                levelSetRows.reserve(loads.size());
                for (std::size_t owner = 0; owner < loads.size(); ++owner)
                {
                    levelSetRows.push_back(wallBindings_[owner].levelSetRow_);
                }
                writeSPHWallLoads(
                    std::filesystem::path(outputDirectory()) / "diagnostics" / "wall_loads.csv",
                    loads, levelSetRows, stepIndex(), time());
            }
        }
        catch (...)
        {
            finalize();
            throw;
        }
    }

    void SPHDEMSolver::advanceCoupling(const DEMParticleStatesHost<LevelSetParticle>& states, Real DEMTime)
    {
        const Real duration = DEMTime - previousDEMTime_.value_or(DEMTime);
        if (!isFinite(duration) || duration < 0)
        {
            throw std::logic_error("SPH coupling requires a finite nondecreasing DEM clock.");
        }
        if (!backend_.isInitialized())
        {
            captureWallInterval(states, 0);
            initializeCoupling(DEMTime);
            previousWallMotions_.swap(currentWallMotions_);
            previousDEMTime_ = DEMTime;
            return;
        }
        if (duration == 0)
        {
            // Reinitializing at the same endpoint must preserve the open wall interval.
            return;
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
        if (elapsed + roundoff < exchangeInterval)
        {
            return;
        }

        captureWallInterval(states, elapsed);
        advanceFluidTo(DEMTime, elapsed);
        previousWallMotions_.swap(currentWallMotions_);
        acousticLimit_ = 0;
    }

    void SPHDEMSolver::initializeCoupling(Real timeOrigin)
    {
        std::vector<std::optional<SPHWallNormalShape>> normalShapes;
        std::vector<bool> movingWalls;
        normalShapes.reserve(wallBindings_.size());
        movingWalls.reserve(wallBindings_.size());
        for (const auto& binding : wallBindings_)
        {
            movingWalls.push_back(binding.moving_);
            normalShapes.push_back(findSPHWallBox(geometries(), static_cast<std::size_t>(binding.geometryIndex_)));
        }
        connectSPHWallBoxes(normalShapes, currentWallMotions_, movingWalls);

        // SPHinXsys pads its input domain by four reference fluid spacings.
        const auto fluidProperties = fluidInputs_.empty() ? fluidConfig_->defaultProperties_ :
            fluidInputs_.front().properties_.value_or(fluidConfig_->defaultProperties_);
        const Vec3 sphinxsysLatticeOrigin = fluidConfig_->domainMinimum_ - Vec3{4 * fluidProperties.spacing_};
        std::vector<WallSample> samples;
        for (std::size_t owner = 0; owner < wallBindings_.size(); ++owner)
        {
            const auto& binding = wallBindings_[owner];
            sampleLevelSetWall(
                samples, geometries(), currentWallMotions_[owner], wallLatticeOrigin_,
                binding.geometryIndex_, *wallSpacing_, owner, movingWalls[owner],
                normalShapes[owner] ? &*normalShapes[owner] : nullptr, &sphinxsysLatticeOrigin);
        }
        backend_.initialize(*fluidConfig_,
                            fluidInputs_,
                            samples,
                            currentWallMotions_,
                            gravity(),
                            timeOrigin,
                            cpuThreadCount_,
                            jets_);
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
        const Real midpointSpacing = 0.5 * (previousDuration + duration);
        currentWallMotions_.resize(wallBindings_.size());
        for (std::size_t owner = 0; owner < wallBindings_.size(); ++owner)
        {
            const auto& binding = wallBindings_[owner];
            const auto row = states[binding.levelSetRow_];
            WallMotion motion{row.position_, row.orientation_, row.velocity_, row.angularVelocity_};
            if (duration > 0 && binding.moving_)
            {
                // DEM velocities at the force callback are staggered. Use the full pose increment instead.
                const auto& previous = previousWallMotions_[owner];
                motion.linearVelocity_ = (motion.position_ - previous.position_) / duration;
                Quaternion rotation = motion.orientation_ * conjugate(previous.orientation_);
                if (rotation.w < 0)
                {
                    rotation = -rotation;
                }
                const Vec3 axis{rotation.x, rotation.y, rotation.z};
                const Real sine = norm(axis);
                motion.angularVelocity_ = sine > 0
                                             ? axis * (2 * std::atan2(sine, rotation.w) / (sine * duration))
                                             : Vec3{};

                // The initial velocity is instantaneous. Later averages are separated by two half intervals.
                motion.linearAcceleration_ = (motion.linearVelocity_ - previous.linearVelocity_) / midpointSpacing;
                motion.angularAcceleration_ = (motion.angularVelocity_ - previous.angularVelocity_) / midpointSpacing;
            }
            currentWallMotions_[owner] = motion;
        }
    }

    std::vector<WallMotion> SPHDEMSolver::sampleWallMotion(Real fraction) const
    {
        auto sampled = currentWallMotions_;
        for (std::size_t owner = 0; owner < wallBindings_.size(); ++owner)
        {
            if (wallBindings_[owner].moving_)
            {
                const auto& first = previousWallMotions_[owner];
                const auto& last = currentWallMotions_[owner];
                sampled[owner].position_ = lerp(first.position_, last.position_, fraction);
                sampled[owner].orientation_ =
                    interpolateWallOrientation(first.orientation_, last.orientation_, fraction);
            }
        }
        return sampled;
    }

    void SPHDEMSolver::advanceFluidTo(Real DEMTime, Real duration)
    {
        const Real startTime = backend_.acceptedTime();
        Real substepStart = startTime;
        Real acousticLimit = acousticLimit_;
        std::vector<WallLoad> averageLoads;
        while (substepStart < DEMTime)
        {
            // The coupling window has positive duration and ends at this DEM endpoint.
            const auto motions = sampleWallMotion((substepStart - startTime) / duration);
            const Real substepEnd = backend_.advanceCouplingStep(motions, DEMTime, acousticLimit, timeStep());
            if (substepStart == startTime && substepEnd == DEMTime)
            {
                return;
            }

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
            substepStart = substepEnd;
            if (substepStart < DEMTime)
            {
                acousticLimit = backend_.acousticTimeStep();
            }
        }
        backend_.publishCouplingLoads(averageLoads);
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
