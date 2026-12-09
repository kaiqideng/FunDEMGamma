/// @file SPHDEMSolver.cpp
#include "sph/solver/SPHDEMSolver.h"

#include "sph/output/SPHOutput.h"
#include "sph/wall/SPHWallNormals.h"
#include "sph/wall/sphWallSampling.h"

#if defined(FUNDEMGAMMA_SPH_HAS_HDF5)
#include "sph/output/SPHAnimationScene.h"
#endif

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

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
        if (state() == DEMSolverState::Configurating && stepIndex() < totalSteps())
        {
            if (!backend_.isInitialized())
            {
                if (!fluidConfig_ || fluidInputs_.empty())
                {
                    throw std::invalid_argument(
                        "Configure the fluid and add particles before initializing SPH coupling.");
                }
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
                        [levelSetRow](const WallBinding& binding)
                        {
                            return binding.levelSetRow == levelSetRow;
                        }))
        {
            throw std::invalid_argument("The DEM level-set row is already bound as an SPH wall.");
        }
        const auto& body = levelSetParticles().host(levelSetRow);
        wallBindings_.push_back({levelSetRow, body.geometryIndex(), body.inverseMass() != 0 || prescribedMotion});
        return wallBindings_.size() - 1;
    }

    void SPHDEMSolver::setGravity(const Vec3& worldGravity)
    {
        requireHealthyCoupling();
        if (backend_.isInitialized() && worldGravity != gravity())
        {
            throw std::logic_error("Gravity is fixed after SPH initialization.");
        }
        DEMSolver::setGravity(worldGravity);
    }

    void SPHDEMSolver::setWallLoadOutputEnabled(bool enabled)
    {
        requireConfigurableCoupling();
        wallLoadOutputEnabled_ = enabled;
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
        captureWallInterval(states, duration);
        if (!backend_.isInitialized())
        {
            initializeCoupling(DEMTime);
        }
        else if (duration > 0)
        {
            advanceFluidTo(DEMTime, duration);
        }
        previousWallMotions_.swap(currentWallMotions_);
        previousDEMTime_ = DEMTime;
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
        const auto& fluidProperties = fluidInputs_.front().properties.value_or(fluidConfig_->defaultProperties);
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
                            cpuThreadCount_);
        std::vector<FluidParticleInput>{}.swap(fluidInputs_);
    }

    void SPHDEMSolver::captureWallInterval(const DEMParticleStatesHost<LevelSetParticle>& states, Real duration)
    {
        const bool hasPreviousSnapshot = previousDEMTime_.has_value();
        const bool timeAdvanced = duration > 0;
        currentWallMotions_.resize(wallBindings_.size());
        for (std::size_t owner = 0; owner < wallBindings_.size(); ++owner)
        {
            const auto& binding = wallBindings_[owner];
            const auto row = states[binding.levelSetRow];
            WallMotion motion{row.position, row.orientation, row.velocity, row.angularVelocity};

            if (hasPreviousSnapshot && binding.moving)
            {
                const auto& previous = previousWallMotions_[owner];
                if (timeAdvanced)
                {
                    // timeAdvanced guarantees a positive duration throughout this owner loop.
                    motion.linearAcceleration = (motion.linearVelocity - previous.linearVelocity) / duration;
                    motion.angularAcceleration = (motion.angularVelocity - previous.angularVelocity) / duration;
                }
                else
                {
                    motion.linearAcceleration = previous.linearAcceleration;
                    motion.angularAcceleration = previous.angularAcceleration;
                }
            }
            currentWallMotions_[owner] = motion;
        }
    }

    std::vector<WallMotion> SPHDEMSolver::sampleWallMotion(Real sampleTime, Real duration) const
    {
        // advanceCoupling only advances the fluid for a positive interval with an existing start time.
        const Real fraction = std::clamp((sampleTime - *previousDEMTime_) / duration, Real{0}, Real{1});
        const bool atEnd = fraction == 1;
        const bool betweenEndpoints = fraction > 0 && !atEnd;
        const auto& endpointMotions = atEnd ? currentWallMotions_ : previousWallMotions_;
        std::vector<WallMotion> sampled;
        sampled.reserve(wallBindings_.size());
        for (std::size_t owner = 0; owner < wallBindings_.size(); ++owner)
        {
            const auto& first = previousWallMotions_[owner];
            const auto& second = currentWallMotions_[owner];
            WallMotion motion = endpointMotions[owner];
            if (betweenEndpoints && wallBindings_[owner].moving)
            {
                motion.position = lerp(first.position, second.position, fraction);
                motion.orientation = interpolateWallOrientation(first.orientation, second.orientation, fraction);
                motion.linearVelocity = lerp(first.linearVelocity, second.linearVelocity, fraction);
                motion.angularVelocity = lerp(first.angularVelocity, second.angularVelocity, fraction);
            }

            // The slopes of the endpoint velocities are held over this positive interval.
            motion.linearAcceleration = second.linearAcceleration;
            motion.angularAcceleration = second.angularAcceleration;
            sampled.push_back(motion);
        }
        return sampled;
    }

    void SPHDEMSolver::advanceFluidTo(Real DEMTime, Real duration)
    {
        Real acceptedTime = backend_.acceptedTime();
        while (acceptedTime < DEMTime)
        {
            // A carried step that now fits must end after the preceding DEM callback, so its
            // successor can sample from the current interval without keeping older endpoints.
            if (!backend_.preparedAcousticTimeStep())
            {
                backend_.prepareAcousticStepForCoupling(sampleWallMotion(acceptedTime, duration));
            }
            const auto nextTime = backend_.advancePreparedStepIfReady(DEMTime);
            if (!nextTime)
            {
                break;
            }
            acceptedTime = *nextTime;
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
        if (state() != DEMSolverState::Configurating || backend_.isInitialized())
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
