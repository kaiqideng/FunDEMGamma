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
                            return binding.levelSetRow == levelSetRow;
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
            stagedFastStart_->wallLoadOutputEnabled = enabled;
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
        SPHBackend::validateFastStart(data.backend);

        const auto ownerCount = data.wallBindings.size();
        if (data.previousWallMotions.size() != ownerCount || data.backend.initialWallMotions.size() != ownerCount ||
            data.previousDEMTime != DEMData.time || data.backend.gravity != DEMData.gravity ||
            data.backend.published.DEMEndpointTime > DEMData.time ||
            (data.backend.pending && data.backend.pending->endTime <= DEMData.time) ||
            data.cpuThreadCount < 0 || !isFinite(data.wallLatticeOrigin) ||
            (!data.wallBindings.empty() && !data.wallSpacing) ||
            (data.wallSpacing && (!isFinite(*data.wallSpacing) || *data.wallSpacing <= 0)))
        {
            throw std::invalid_argument("The coupled fast-start metadata does not match its DEM endpoint.");
        }

        std::vector<bool> boundRows(DEMData.levelSetParticles.size());
        for (std::size_t index = 0; index < ownerCount; ++index)
        {
            const auto& binding = data.wallBindings[index];
            const auto& motion = data.previousWallMotions[index];
            if (binding.levelSetRow >= boundRows.size() || boundRows[binding.levelSetRow] ||
                binding.geometryIndex != DEMData.levelSetParticles[binding.levelSetRow].geometryIndex() ||
                (!binding.moving && DEMData.levelSetParticles[binding.levelSetRow].inverseMass() != 0))
            {
                throw std::invalid_argument("The coupled fast-start wall bindings do not match the saved DEM model.");
            }
            boundRows[binding.levelSetRow] = true;

            const Real orientationNorm = normSquared(motion.orientation);
            if (!isFinite(motion.position) || !isFinite(orientationNorm) || std::abs(orientationNorm - 1) > 1e-8 ||
                !isFinite(motion.linearVelocity) || !isFinite(motion.angularVelocity) ||
                !isFinite(motion.linearAcceleration) || !isFinite(motion.angularAcceleration))
            {
                throw std::invalid_argument("The coupled fast-start wall history contains invalid motion.");
            }
        }
        for (const auto& sample : data.backend.wallSamples)
        {
            if (sample.ownerIndex >= ownerCount || sample.moving != data.wallBindings[sample.ownerIndex].moving)
            {
                throw std::invalid_argument("A coupled fast-start sample does not match its saved DEM wall binding.");
            }
        }

        // Keep the fluid phase and wall loads relative to the new DEM time origin.
        const Real savedDEMTime = data.previousDEMTime;
        auto& published = data.backend.published;
        published.DEMEndpointTime -= savedDEMTime;
        published.acceptedTime -= savedDEMTime;
        published.positionCommitTime -= savedDEMTime;
        for (auto& load : published.wallLoads)
        {
            load.sampleTime -= savedDEMTime;
            load.wallMotionTime -= savedDEMTime;
        }
        if (data.backend.pending)
        {
            auto& step = *data.backend.pending;
            step.startTime = published.acceptedTime;
            step.endTime = step.startTime + step.dt;
        }
        data.previousDEMTime = 0;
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
        backend_.captureFastStart(data.backend);
        data.wallBindings = wallBindings_;
        data.previousWallMotions = previousWallMotions_;
        data.previousDEMTime = previousDEMTime_.value();
        data.wallSpacing = wallSpacing_;
        data.wallLatticeOrigin = wallLatticeOrigin_;
        data.wallLoadOutputEnabled = wallLoadOutputEnabled_;
        data.cpuThreadCount = cpuThreadCount_;
        writeSPHFastStart(file, data);
#else
        (void)file;
        throw std::logic_error("Writing coupled fast-start files requires HDF5 support.");
#endif
    }

    void SPHDEMSolver::restoreCoupling()
    {
        auto& data = *stagedFastStart_;
        const int threadCount = cpuThreadCount_ == 0 ? data.cpuThreadCount : cpuThreadCount_;
        backend_.restoreFastStart(data.backend, threadCount);
        cpuThreadCount_ = threadCount;
        fluidConfig_ = data.backend.config;
        wallBindings_.swap(data.wallBindings);
        previousWallMotions_.swap(data.previousWallMotions);
        previousDEMTime_ = data.previousDEMTime;
        wallSpacing_ = data.wallSpacing;
        wallLatticeOrigin_ = data.wallLatticeOrigin;
        wallLoadOutputEnabled_ = data.wallLoadOutputEnabled;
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
                    levelSetRows.push_back(wallBindings_[owner].levelSetRow);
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
            movingWalls.push_back(binding.moving);
            normalShapes.push_back(findSPHWallBox(geometries(), static_cast<std::size_t>(binding.geometryIndex)));
        }
        connectSPHWallBoxes(normalShapes, currentWallMotions_, movingWalls);

        // SPHinXsys pads its input domain by four reference fluid spacings.
        const auto fluidProperties = fluidInputs_.empty() ? fluidConfig_->defaultProperties :
            fluidInputs_.front().properties.value_or(fluidConfig_->defaultProperties);
        const Vec3 sphinxsysLatticeOrigin = fluidConfig_->domainMinimum - Vec3{4 * fluidProperties.spacing};
        std::vector<WallSample> samples;
        for (std::size_t owner = 0; owner < wallBindings_.size(); ++owner)
        {
            const auto& binding = wallBindings_[owner];
            sampleLevelSetWall(
                samples, geometries(), currentWallMotions_[owner], wallLatticeOrigin_,
                binding.geometryIndex, *wallSpacing_, owner, movingWalls[owner],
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
            previousDuration = previousLoad.sampleTime - previousLoad.wallMotionTime;
        }
        const Real midpointSpacing = 0.5 * (previousDuration + duration);
        currentWallMotions_.resize(wallBindings_.size());
        for (std::size_t owner = 0; owner < wallBindings_.size(); ++owner)
        {
            const auto& binding = wallBindings_[owner];
            const auto row = states[binding.levelSetRow];
            WallMotion motion{row.position, row.orientation, row.velocity, row.angularVelocity};
            if (duration > 0 && binding.moving)
            {
                // DEM velocities at the force callback are staggered. Use the full pose increment instead.
                const auto& previous = previousWallMotions_[owner];
                motion.linearVelocity = (motion.position - previous.position) / duration;
                Quaternion rotation = motion.orientation * conjugate(previous.orientation);
                if (rotation.w < 0)
                {
                    rotation = -rotation;
                }
                const Vec3 axis{rotation.x, rotation.y, rotation.z};
                const Real sine = norm(axis);
                motion.angularVelocity = sine > 0
                                             ? axis * (2 * std::atan2(sine, rotation.w) / (sine * duration))
                                             : Vec3{};

                // The initial velocity is instantaneous. Later averages are separated by two half intervals.
                motion.linearAcceleration = (motion.linearVelocity - previous.linearVelocity) / midpointSpacing;
                motion.angularAcceleration = (motion.angularVelocity - previous.angularVelocity) / midpointSpacing;
            }
            currentWallMotions_[owner] = motion;
        }
    }

    std::vector<WallMotion> SPHDEMSolver::sampleWallMotion(Real fraction) const
    {
        auto sampled = currentWallMotions_;
        for (std::size_t owner = 0; owner < wallBindings_.size(); ++owner)
        {
            if (wallBindings_[owner].moving)
            {
                const auto& first = previousWallMotions_[owner];
                const auto& last = currentWallMotions_[owner];
                sampled[owner].position = lerp(first.position, last.position, fraction);
                sampled[owner].orientation = interpolateWallOrientation(first.orientation, last.orientation, fraction);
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
                    averageLoads[owner].torqueCenter = loads[owner].torqueCenter;
                    averageLoads[owner].wallMotionTime = startTime;
                    averageLoads[owner].sampleTime = DEMTime;
                }
            }
            // Sum each impulse about one reference point before applying it at the DEM center.
            const Real weight = (substepEnd - substepStart) / duration;
            for (std::size_t owner = 0; owner < loads.size(); ++owner)
            {
                const auto& load = loads[owner];
                auto& average = averageLoads[owner];
                average.force += weight * load.force;
                average.torque += weight * (load.torque + cross(load.torqueCenter - average.torqueCenter, load.force));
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
            if (binding.levelSetRow >= levelSetParticles().size() ||
                levelSetParticles().host(binding.levelSetRow).geometryIndex() != binding.geometryIndex)
            {
                throw std::invalid_argument("An SPH wall binding no longer matches its native level-set geometry.");
            }
            if (binding.geometryIndex < 0 || static_cast<std::size_t>(binding.geometryIndex) >= geometries().size())
            {
                throw std::invalid_argument("An SPH wall binding references an invalid level-set geometry.");
            }
        }
    }
} // namespace fundem
