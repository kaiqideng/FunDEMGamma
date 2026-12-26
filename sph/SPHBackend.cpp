/// @file SPHBackend.cpp
#include "sph/SPHBackend.h"

#include "sph/SPHSurfaceTension.h"
#include "sph/backend/JetInlet.h"
#include "sph/backend/WallParticleGroup.h"
#include "sph/backend/checkpoint.h"
#include "sph/backend/nativeParticles.h"
#include "sph/wall/sphWallSampling.h"
#if FUNDEMGAMMA_SPH_HAS_GPU
#include "sph/backend/GpuAcousticStep.h"
#include "sph/output/SPHFastStart.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#endif

#include "sphinxsys.h"

#include <tbb/task_arena.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>

namespace fundem
{
    using namespace detail;

    namespace
    {
        constexpr std::size_t k_sortInterval{100};
        constexpr Real k_advectionCfl{0.25}; ///< Same displacement scale as the native advection step.
        // Matches the pinned SPHinXsys 3D dam break's blend toward identity for weak kernel support.
        constexpr Real k_linearCorrectionThreshold{0.5};

        std::mutex nativeInitialization; ///< Serializes native process-wide setup and system construction.

        /// Uses the physical SPHinXsys system without writing its automatic domain visualization.
        class SPHSystemWithoutDomainOutput final : public SPH::SPHSystem
        {
        public:
            SPHSystemWithoutDomainOutput(const SPH::BoundingBoxd& bounds, Real spacing)
                : SPHSystem(true, bounds, spacing, std::max(1u, std::thread::hardware_concurrency()))
            {
            }
        };

        /// Reserves a staging directory beside the native output path for a same-filesystem rename.
        /// @param output Native output path being staged.
        std::filesystem::path createSphinxsysIOStagingDirectory(const std::filesystem::path& output)
        {
            for (std::size_t index = 0;; ++index)
            {
                const auto path = output.parent_path() / (".sphinxsys-io-" + std::to_string(index));
                std::error_code error;
                if (std::filesystem::create_directory(path, error))
                {
                    return path;
                }
                if (error && error != std::errc::file_exists)
                {
                    throw std::filesystem::filesystem_error("Cannot stage SPHinXsys output", path, error);
                }
            }
        }

        /// Restores the saved output after removing the native constructor's empty directory.
        /// @param output Original location of the output.
        /// @param savedOutput Staged output. It remains there if the original location cannot be restored.
        void restoreSphinxsysOutput(const std::filesystem::path& output, const std::filesystem::path& savedOutput)
        {
            const auto status = std::filesystem::symlink_status(output);
            if (std::filesystem::is_directory(status))
            {
                // The constructor only creates an empty placeholder. A nonempty directory makes remove throw.
                std::filesystem::remove(output);
            }
            else if (std::filesystem::exists(status))
            {
                throw std::filesystem::filesystem_error(
                    "Unexpected entry while restoring SPHinXsys output", output,
                    std::make_error_code(std::errc::file_exists));
            }
            std::filesystem::rename(savedOutput, output);
        }

        /// Initializes the native singleton without letting it rotate output or delete its previous backup.
        /// The caller holds the native initialization mutex.
        void initializeSphinxsysIO()
        {
            try
            {
                (void)SPH::IO::getEnvironment();
                return;
            }
            catch (const std::runtime_error&)
            {
                // The getter throws when native SPHinXsys IO has not been initialized in this process.
            }

            const auto output = std::filesystem::current_path() / "output";
            if (!std::filesystem::exists(std::filesystem::symlink_status(output)))
            {
                (void)SPH::IO::initEnvironment();
                return;
            }

            // DEM has already applied its own cleanup policy. Keep its model or any unrelated output intact.
            const auto stagingDirectory = createSphinxsysIOStagingDirectory(output);
            const auto savedOutput = stagingDirectory / "output";
            try
            {
                std::filesystem::rename(output, savedOutput);
            }
            catch (...)
            {
                std::error_code ignored;
                std::filesystem::remove(stagingDirectory, ignored);
                throw;
            }

            std::exception_ptr initializationError;
            try
            {
                (void)SPH::IO::initEnvironment();
            }
            catch (...)
            {
                initializationError = std::current_exception();
            }

            try
            {
                restoreSphinxsysOutput(output, savedOutput);
            }
            catch (...)
            {
                std::throw_with_nested(
                    std::runtime_error("Could not restore SPHinXsys output saved at " + savedOutput.string()));
            }

            std::error_code ignored;
            std::filesystem::remove(stagingDirectory, ignored);
            if (initializationError)
            {
                std::rethrow_exception(initializationError);
            }
        }

        /// Native operators selected once at initialization. Both policies use the same time loop.
        class FluidDynamics
        {
        public:
            /// @tparam t_policy Execution policy used for all operations on this fluid.
            template <class t_policy>
            FluidDynamics(t_policy policy, SPH::FluidBody& body, const Vec3& gravity, Real referenceVelocity,
                          KernelCorrection kernelCorrection, WallParticleGroup* fixed, WallParticleGroup* moving,
                          const std::vector<JetInlet>& inlets)
                : inner_(body)
            {
                using namespace SPH::fluid_dynamics;
                fluidCellListUpdate_ = std::make_unique<SPH::UpdateCellLinkedList<t_policy, SPH::RealBody>>(body);
                updateInner_ = std::make_unique<SPH::UpdateRelation<t_policy, SPH::Inner<>>>(inner_);
                sort_ = std::make_unique<SPH::ParticleSortCK<t_policy>>(body);
                gravityForce_ = std::make_unique<SPH::StateDynamics<t_policy, SPH::GravityForceCK<SPH::Gravity>>>(
                    body, SPH::Gravity(toSphinxsysVector(gravity)));
                advectionSetup_ = std::make_unique<SPH::StateDynamics<t_policy, AdvectionStepSetup>>(body);
                updatePosition_ = std::make_unique<SPH::StateDynamics<t_policy, UpdateParticlePosition>>(body);
                switch (kernelCorrection)
                {
                case KernelCorrection::None:
                    bindInteractions<SPH::NoKernelCorrectionCK>(policy, fixed, moving, inlets);
                    break;
                case KernelCorrection::Linear:
                    bindInteractions<SPH::LinearCorrectionCK>(policy, fixed, moving, inlets);
                    break;
                default:
                    throw std::invalid_argument("Unknown SPH kernel gradient correction.");
                }
                using Regularize = DensityRegularization<SPH::SPHBody, SPH::WeaklyCompressibleFluid, SPH::FreeSurface>;
                regularizeDensity_ = std::make_unique<SPH::StateDynamics<t_policy, Regularize>>(body);
#if FUNDEMGAMMA_SPH_HAS_GPU
                if constexpr (std::is_same_v<t_policy, GpuExecutionPolicy>)
                {
                    gpuTimeSteps_ = std::make_unique<GpuTimeSteps>(body, referenceVelocity);
                    return;
                }
#endif
                advectionTimeStep_ = std::make_unique<SPH::ReduceDynamicsCK<t_policy, AdvectionTimeStepCK>>(
                    body, referenceVelocity);
                acousticTimeStep_ = std::make_unique<SPH::ReduceDynamicsCK<
                    t_policy, AcousticTimeStepCK<SPH::WeaklyCompressibleFluid>>>(body);
            }

            /// Estimate the acoustic limit and, on the first substep, the advection limit.
            Real estimateTimeSteps(Real* advectionTimeStep = nullptr)
            {
#if FUNDEMGAMMA_SPH_HAS_GPU
                if (gpuTimeSteps_)
                {
                    return gpuTimeSteps_->launchEstimate(advectionTimeStep);
                }
#endif
                if (advectionTimeStep)
                {
                    *advectionTimeStep = advectionTimeStep_->exec();
                }
                return acousticTimeStep_->exec();
            }

            /// Recompute the gradient correction before applying the viscous force.
            void updateViscosity()
            {
                if (correctionMatrix_)
                {
                    correctionMatrix_->exec();
                }
                viscosity_->exec();
            }

            SPH::Inner<> inner_;
            std::unique_ptr<SPH::BaseDynamics<void>> fluidCellListUpdate_;
            std::unique_ptr<SPH::BaseDynamics<void>> updateInner_;
            std::unique_ptr<SPH::BaseDynamics<void>> sort_;
            std::unique_ptr<SPH::BaseDynamics<void>> gravityForce_;
            std::unique_ptr<SPH::BaseDynamics<void>> advectionSetup_;
            std::unique_ptr<SPH::BaseDynamics<void>> updatePosition_;
            std::unique_ptr<SPH::BaseDynamics<void>> correctionMatrix_;
#if FUNDEMGAMMA_SPH_HAS_GPU
            std::unique_ptr<SPH::BaseDynamics<void>> gpuAcousticStep_;
#endif
            std::unique_ptr<SPH::BaseDynamics<void>> firstAcousticHalf_;
            std::unique_ptr<SPH::BaseDynamics<void>> secondAcousticHalf_;
            std::unique_ptr<SPH::BaseDynamics<void>> viscosity_;
            std::unique_ptr<SPH::BaseDynamics<void>> compressionSummation_;
            std::unique_ptr<SPH::BaseDynamics<void>> regularizeDensity_;
        private:
#if FUNDEMGAMMA_SPH_HAS_GPU
            std::unique_ptr<GpuTimeSteps> gpuTimeSteps_;
#endif
            std::unique_ptr<SPH::BaseDynamics<Real>> advectionTimeStep_;
            std::unique_ptr<SPH::BaseDynamics<Real>> acousticTimeStep_;

            /// Register the fluid and wall operators before erasing their policy-specific types.
            /// @tparam t_correction Gradient correction shared by both acoustic halves and viscosity.
            /// @tparam t_policy Native host or device execution policy.
            template <class t_correction, class t_policy>
            void bindInteractions(t_policy, WallParticleGroup* fixed, WallParticleGroup* moving,
                                  [[maybe_unused]] const std::vector<JetInlet>& inlets)
            {
                using namespace SPH::fluid_dynamics;
                using Correction = SPH::InteractionDynamicsCK<t_policy,
                    SPH::LinearCorrectionMatrix<SPH::Inner<SPH::WithUpdate>>>;
                using Momentum = SPH::InteractionDynamicsCK<t_policy,
                    AcousticStep1stHalf<SPH::Inner<SPH::OneLevel, Riemann, t_correction>>>;
                using Density = SPH::InteractionDynamicsCK<t_policy,
                    AcousticStep2ndHalf<SPH::Inner<SPH::OneLevel, Riemann, t_correction>>>;
                using Viscous = SPH::InteractionDynamicsCK<t_policy,
                    ViscousForceCK<SPH::Inner<SPH::WithUpdate, SPH::Viscosity, t_correction>>>;
                using Compression = SPH::InteractionDynamicsCK<t_policy, CompressionSummation<SPH::Inner<>>>;
                std::unique_ptr<Correction> correction;
                if constexpr (std::is_same_v<t_correction, SPH::LinearCorrectionCK>)
                {
                    correction = std::make_unique<Correction>(inner_, k_linearCorrectionThreshold);
                }
#if FUNDEMGAMMA_SPH_HAS_GPU
                if constexpr (std::is_same_v<t_policy, GpuExecutionPolicy>)
                {
                    gpuAcousticStep_ = std::make_unique<GpuAcousticStep<t_correction>>(inner_, fixed, moving, inlets);
                }
                else
#endif
                {
                    auto momentum = std::make_unique<Momentum>(inner_);
                    auto density = std::make_unique<Density>(inner_);
                    for (auto* wall : {fixed, moving})
                    {
                        if (wall)
                        {
                            auto& contact = wall->fluidToWall();
                            momentum->template addPostContactInteraction<SPH::Wall, Riemann, t_correction>(contact);
                            density->template addPostContactInteraction<SPH::Wall, Riemann, t_correction>(contact);
                        }
                    }
                    for (auto* wall : {fixed, moving})
                    {
                        if (wall)
                        {
                            density->template addGeneralPostInteraction<
                                SPH::FSI::PressureForceFromFluid, SPH::WithUpdate, Riemann, t_correction>(
                                    wall->wallToFluid());
                        }
                    }
                    firstAcousticHalf_ = std::move(momentum);
                    secondAcousticHalf_ = std::move(density);
                }
                auto viscosity = std::make_unique<Viscous>(inner_);
                auto compression = std::make_unique<Compression>(inner_);
                for (auto* wall : {fixed, moving})
                {
                    if (!wall)
                    {
                        continue;
                    }
                    auto& contact = wall->fluidToWall();
                    compression->template addPostContactInteraction<>(contact);
                    if (correction)
                    {
                        correction->template addPostContactInteraction<>(contact);
                    }
                    viscosity->template addPostContactInteraction<SPH::Wall, SPH::Viscosity, t_correction>(contact);
                }
                for (auto* wall : {fixed, moving})
                {
                    if (wall)
                    {
                        auto& contact = wall->wallToFluid();
                        viscosity->template addGeneralPostInteraction<
                            SPH::FSI::ViscousForceFromFluid, SPH::WithUpdate, SPH::Viscosity, t_correction>(contact);
                        wall->bindForceFields();
                    }
                }
                correctionMatrix_ = std::move(correction);
                viscosity_ = std::move(viscosity);
                compressionSummation_ = std::move(compression);
            }
        };
    } // namespace

    struct SPHBackend::Impl
    {
        tbb::task_arena cpuArena_;
        using PendingAcousticStep = SPHFastStartPendingAcousticStep;

        /// Creates policy-specific native operators once, before accepting state.
        /// @tparam t_policy Host or device policy for both the fluid and its walls.
        template <class t_policy>
        Impl(t_policy policy, const FluidConfig& config,
             const FluidProperties& properties,
             const std::vector<FluidParticleInput>& fluid,
             const std::vector<WallSample>& walls,
             const std::vector<WallMotion>& initialWallMotions,
             const Vec3& gravity,
             Real timeOrigin,
             int cpuThreadCount,
             const std::vector<FluidJet>& jets,
             const SPHBackendFastStartData* saved = nullptr)
            : cpuArena_(cpuThreadCount > 0 ? cpuThreadCount : tbb::task_arena::automatic),
              bounds_(toSphinxsysVector(config.domainMinimum_), toSphinxsysVector(config.domainMaximum_)),
              system_(bounds_, properties.spacing_),
              fluid_(system_, SPH::makeShared<SPH::GeometricShapeBox>(bounds_, "Fluid")),
              config_(config), properties_(properties), gravity_(gravity), wallSamples_(walls),
              initialWallMotions_(initialWallMotions), fixedWallOwners_(initialWallMotions.size())
        {
            cpuArena_.execute([&]
            {
                inlets_ = initializeJets(jets, properties, config, saved);
                published_.jetCount_ = inlets_.size();
                initializeBodies(policy, fluid, timeOrigin, saved);
            });
        }

        /// Creates native bodies and initializes their particle fields.
        /// @tparam t_policy Execution policy of the native operators.
        template <class t_policy>
        void initializeBodies(t_policy policy,
                              const std::vector<FluidParticleInput>& fluid,
                              Real timeOrigin,
                              const SPHBackendFastStartData* saved)
        {
            // Input validation guarantees positive finite spacing and reference density.
            const Real smoothingRatio = properties_.smoothingLength_ / properties_.spacing_;
            fluid_.defineAdaptationRatios(smoothingRatio);
            const Real referenceDensity = properties_.referenceDensity_;
            equationOfState_ = &fluid_.defineMatterMaterial<SPH::WeaklyCompressibleFluid>(
                referenceDensity, properties_.soundSpeed_);
            fluid_.addMaterialProperty<SPH::Viscosity>(properties_.dynamicViscosity_);

            std::vector<detail::ParticlePositionAndVolume> points;
            // A checkpoint already has positions and masses in native order. Avoid rebuilding public input rows.
            const std::size_t fluidCount = saved ? saved->fluid_.size() : fluid.size();
            points.reserve(fluidCount);
            for (std::size_t row = 0; row < fluidCount; ++row)
            {
                const auto& position = saved ? saved->fluid_[row].position_ : fluid[row].position_;
                const Real mass = saved ? saved->fluid_[row].mass_ : fluid[row].mass_;
                points.push_back({toSphinxsysVector(position), mass / referenceDensity});
            }
            // Keep one spare row because the pinned backend treats a completely full buffer as exhausted.
            std::size_t reserve = inlets_.empty() ? 0 : 1;
            for (const auto& inlet : inlets_)
            {
                const auto remainingLayers = inlet.layerCount_ - inlet.layerStarts_.size();
                const auto available = std::numeric_limits<SPH::UnsignedInt>::max() - fluidCount - reserve;
                // Each section includes its center.
                if (remainingLayers > available / inlet.section_.size())
                {
                    throw std::length_error("The SPH jet supply exceeds native particle capacity.");
                }
                reserve += remainingLayers * inlet.section_.size();
            }
            fluidRows_ = &fluid_.generateParticles<SPH::BaseParticles, detail::ParticlePositionsAndVolumes>(
                points, static_cast<SPH::UnsignedInt>(reserve));
            if (fluidRows_->TotalRealParticles() != fluidCount)
            {
                throw std::runtime_error("The SPHinXsys backend generated a different fluid particle count.");
            }

            std::vector<std::size_t> fixed;
            std::vector<std::size_t> moving;
            wallRadii_.resize(initialWallMotions_.size());
            for (std::size_t index = 0; index < wallSamples_.size(); ++index)
            {
                const auto& sample = wallSamples_[index];
                if (sample.moving_)
                {
                    moving.push_back(index);
                    auto& radius = wallRadii_[sample.ownerIndex_];
                    radius = std::max(radius, norm(sample.localPosition_));
                }
                else
                {
                    fixed.push_back(index);
                    fixedWallOwners_[sample.ownerIndex_] = true;
                }
            }
            if (!fixed.empty())
            {
                fixedWall_ = std::make_unique<WallParticleGroup>(
                    policy, system_, fluid_, bounds_, wallSamples_, initialWallMotions_,
                    std::move(fixed), false, smoothingRatio);
            }
            if (!moving.empty())
            {
                movingWall_ = std::make_unique<WallParticleGroup>(
                    policy, system_, fluid_, bounds_, wallSamples_, initialWallMotions_,
                    std::move(moving), true, smoothingRatio);
            }
            dynamics_ = std::make_unique<FluidDynamics>(
                policy, fluid_, gravity_, config_.referenceVelocity_, config_.kernelCorrection_,
                fixedWall_.get(), movingWall_.get(), inlets_);
            if (properties_.surfaceTension_ > 0)
            {
                surfaceTension_ = std::make_unique<detail::SPHSurfaceTension>(
                    fluid_, dynamics_->inner_, properties_, !inlets_.empty(), policy);
            }
            originalId_ = fluidRows_->getVariableDataByName<SPH::UnsignedInt>("OriginalID");
            position_ = fluidRows_->getVariableDataByName<SPH::Vecd>("Position");
            velocity_ = fluidRows_->getVariableDataByName<SPH::Vecd>("Velocity");
            density_ = fluidRows_->getVariableDataByName<SPH::Real>("Density");
            compression_ = fluidRows_->getVariableDataByName<SPH::Real>("Compression");
            for (auto& inlet : inlets_)
            {
                inlet.bindVelocityCondition(fluid_, properties_.spacing_, policy);
            }
            candidateWallLoads_.reserve(initialWallMotions_.size());
#if FUNDEMGAMMA_SPH_HAS_GPU
            if constexpr (std::is_same_v<t_policy, GpuExecutionPolicy>)
            {
                gpuQueue_ = &SPH::execution::execution_instance.getQueue();
            }
#endif
            if (saved)
            {
                restoreFastStart(*saved, policy);
                return;
            }

            auto* mass = fluidRows_->getVariableDataByName<SPH::Real>("Mass");
            auto* pressure = fluidRows_->getVariableDataByName<SPH::Real>("Pressure");
            for (std::size_t row = 0; row < fluid.size(); ++row)
            {
                velocity_[row] = toSphinxsysVector(fluid[row].velocity_);
                mass[row] = fluid[row].mass_;
                density_[row] = fluid[row].density_;
                // Input validation guarantees positive finite reference density.
                compression_[row] = density_[row] / referenceDensity;
                pressure[row] = equationOfState_->getPressure(density_[row]);
            }

#if FUNDEMGAMMA_SPH_HAS_GPU
            if constexpr (std::is_same_v<t_policy, GpuExecutionPolicy>)
            {
                // Some CK constructors delegate fields before we finish setting their initial values.
                fluidRows_->getVariableByName<SPH::Vecd>("Velocity")->finalizeLoadIn(policy);
                for (const char* field : {"Mass", "Density", "Compression", "Pressure"})
                {
                    fluidRows_->getVariableByName<SPH::Real>(field)->finalizeLoadIn(policy);
                }
            }
#endif
            injectJetParticles(0);
            if (fluidRows_->TotalRealParticles() > 0)
            {
                dynamics_->gravityForce_->exec();
            }
            if (fixedWall_)
            {
                fixedWall_->refreshWallCellList();
            }
            // A jet always opens its first window after activating the inlet rows.
            // Only a non-jet start reuses the initial relations on the first acoustic step.
            if (inlets_.empty())
            {
                refreshRelations();
            }
            published_.wallLoads_.reserve(initialWallMotions_.size());
            published_.DEMEndpointTime_ = timeOrigin;
            published_.acceptedTime_ = timeOrigin;
            published_.positionCommitTime_ = timeOrigin;
        }

#if FUNDEMGAMMA_SPH_HAS_GPU
        /// Each native wall group has its own row numbering, in binding order within the group.
        void bindDeviceWalls(const std::vector<SPHFastStartBinding>& bindings,
                             const std::vector<WallMotion>& acceptedMotions)
        {
            if (bindings.empty())
            {
                return;
            }

            // Each group reads a contiguous chunk of samples belonging to exactly one owner.
            constexpr std::size_t k_samplesPerChunk = 1024;
            std::vector<std::array<std::size_t, 3>> chunks;
            std::vector<std::size_t> chunkOffsets{0};
            std::vector<WallLoad> loads(bindings.size());
            std::vector<WallSample> movingSamples;
            std::size_t fixedCount = 0;
            std::size_t next = 0;
            for (std::size_t owner = 0; owner < bindings.size(); ++owner)
            {
                const bool moving = bindings[owner].moving_;
                loads[owner].torqueCenter_ = initialWallMotions_[owner].position_;
                const auto firstSample = moving ? movingSamples.size() : fixedCount;
                while (next < wallSamples_.size() && wallSamples_[next].ownerIndex_ == owner)
                {
                    if (moving)
                    {
                        movingSamples.push_back(wallSamples_[next]);
                    }
                    else
                    {
                        ++fixedCount;
                    }
                    ++next;
                }
                const auto endSample = moving ? movingSamples.size() : fixedCount;
                for (auto begin = firstSample; begin < endSample; begin += k_samplesPerChunk)
                {
                    chunks.push_back({owner, begin, std::min(begin + k_samplesPerChunk, endSample)});
                }
                chunkOffsets.push_back(chunks.size());
            }
            if (next != wallSamples_.size())
            {
                throw std::logic_error("GPU wall samples must be grouped by their owner.");
            }
            uploadDeviceArray(deviceBindings_, bindings);
            uploadDeviceArray(deviceWallChunkOffsets_, chunkOffsets);
            wallChunkCount_ = chunks.size();
            if (!chunks.empty())
            {
                uploadDeviceArray(deviceWallChunks_, chunks);
                deviceWallChunkLoads_.reset(SPH::allocateDeviceOnly<std::array<Vec3, 2>>(wallChunkCount_));
                if (!deviceWallChunkLoads_)
                {
                    throw std::bad_alloc();
                }
            }
            // A restart can occur while DEM is still using the last published reaction.
            uploadDeviceArray(deviceWallLoads_, published_.wallLoads_.empty() ? loads : published_.wallLoads_);
            uploadDeviceArray(deviceAccumulatedLoads_, loads);
            if (!movingSamples.empty())
            {
                uploadDeviceArray(deviceMovingSamples_, movingSamples);
                uploadDeviceArray(deviceWallRadii_, wallRadii_);
                uploadDeviceArray(devicePreviousMotions_, acceptedMotions);
                uploadDeviceArray(deviceCurrentMotions_, acceptedMotions);
                maximumWallSpeed_.reset(SPH::allocateHostStaging<Real>(1));
                if (!maximumWallSpeed_)
                {
                    throw std::bad_alloc();
                }
                maximumWallSpeed_[0] = 0;
            }
        }

        /// Borrow a native device column only for the duration of a synchronous launch.
        static SPH::Vecd* wallField(WallParticleGroup* group, const char* name)
        {
            return group ? group->particles().getVariableByName<SPH::Vecd>(name)->DelegatedData(GpuExecutionPolicy{})
                         : nullptr;
        }

        /// Refresh velocity and acceleration at every acoustic start. Keep geometry aligned with its neighbors.
        void launchUpdateMovingSamples(Real fraction, bool updateGeometry)
        {
            auto* positions = wallField(movingWall_.get(), "Position");
            auto* normals = wallField(movingWall_.get(), "NormalDirection");
            auto* velocities = wallField(movingWall_.get(), "Velocity");
            auto* accelerations = wallField(movingWall_.get(), "Acceleration");
            const auto* samples = deviceMovingSamples_.get();
            const auto* previous = devicePreviousMotions_.get();
            const auto* current = deviceCurrentMotions_.get();
            const auto count = movingWall_->particles().TotalRealParticles();
            gpuQueue_->parallel_for(sycl::range<1>(count), [=](sycl::id<1> item)
            {
                const auto row = item[0];
                const auto& sample = samples[row];
                auto motion = current[sample.ownerIndex_];
                interpolateWallPose(motion, previous[sample.ownerIndex_], fraction);
                Vec3 position, normal, velocity, acceleration;
                transformWallSample(position, normal, velocity, acceleration, sample, motion);
                if (updateGeometry)
                {
                    positions[row] = toSphinxsysVector(position);
                    normals[row] = toSphinxsysVector(normal);
                }
                velocities[row] = toSphinxsysVector(velocity);
                accelerations[row] = toSphinxsysVector(acceleration);
            }).wait_and_throw();
        }

        /// Reduce wall samples in parallel, then shift each torque to the start of the exchange
        /// before accumulating the duration-weighted reaction. No floating-point atomic updates.
        void launchAccumulateWallLoads(const PendingAcousticStep& step, Real exchangeStartTime, Real demEndpointTime)
        {
            const auto* fixedPositions = wallField(fixedWall_.get(), "Position");
            const auto* fixedForces = wallField(fixedWall_.get(), "Force");
            const auto* fixedPriorForces = wallField(fixedWall_.get(), "ForcePrior");
            const auto* movingPositions = wallField(movingWall_.get(), "Position");
            const auto* movingForces = wallField(movingWall_.get(), "Force");
            const auto* movingPriorForces = wallField(movingWall_.get(), "ForcePrior");
            const auto* previous = devicePreviousMotions_.get();
            const auto* current = deviceCurrentMotions_.get();
            const auto* bindings = deviceBindings_.get();
            const auto* chunkOffsets = deviceWallChunkOffsets_.get();
            const auto* chunks = deviceWallChunks_.get();
            auto* partialLoads = deviceWallChunkLoads_.get();
            auto* totals = deviceAccumulatedLoads_.get();
            const Real endTime = step.endTime_;
            const bool first = step.startTime_ == exchangeStartTime;
            // The accepted exchange spans a positive number of DEM steps.
            const Real duration = demEndpointTime - exchangeStartTime;
            const Real fraction = (step.startTime_ - exchangeStartTime) / duration;
            const Real weight = (endTime - step.startTime_) / duration;
            const auto acousticCenter = [=](std::size_t owner)
            {
                return bindings[owner].moving_
                    ? lerp(previous[owner].position_, current[owner].position_, fraction)
                    : totals[owner].torqueCenter_;
            };

            sycl::event partialsReady;
            if (wallChunkCount_ > 0)
            {
                constexpr std::size_t k_groupSize = 128;
                const sycl::nd_range<1> work{wallChunkCount_ * k_groupSize, k_groupSize};
                partialsReady = gpuQueue_->parallel_for(work, [=](sycl::nd_item<1> item)
                {
                    const auto chunk = item.get_group_linear_id();
                    const auto lane = item.get_local_linear_id();
                    const auto [owner, begin, end] = chunks[chunk];
                    const bool moving = bindings[owner].moving_;
                    const auto* positions = moving ? movingPositions : fixedPositions;
                    const auto* forces = moving ? movingForces : fixedForces;
                    const auto* priorForces = moving ? movingPriorForces : fixedPriorForces;
                    const Vec3 center = acousticCenter(owner);
                    Vec3 force{};
                    Vec3 torque{};
                    for (auto sample = begin + lane; sample < end; sample += k_groupSize)
                    {
                        const SPH::Vecd reaction = forces[sample] + priorForces[sample];
                        const auto& point = positions[sample];
                        const Vec3 sampleForce{reaction[0], reaction[1], reaction[2]};
                        const Vec3 leverArm{point[0] - center.x, point[1] - center.y, point[2] - center.z};
                        force += sampleForce;
                        torque += cross(leverArm, sampleForce);
                    }
                    for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
                    {
                        force[axis] = sycl::reduce_over_group(item.get_group(), force[axis], sycl::plus<Real>{});
                        torque[axis] = sycl::reduce_over_group(item.get_group(), torque[axis], sycl::plus<Real>{});
                    }
                    if (lane == 0)
                    {
                        partialLoads[chunk] = {force, torque};
                    }
                });
            }
            gpuQueue_->parallel_for(sycl::range<1>(initialWallMotions_.size()), partialsReady, [=](sycl::id<1> item)
            {
                const auto owner = item[0];
                auto& load = totals[owner];
                if (bindings[owner].moving_)
                {
                    load.torqueCenter_ = previous[owner].position_;
                }
                const Vec3 center = acousticCenter(owner);
                Vec3 force{};
                Vec3 torque{};
                for (auto chunk = chunkOffsets[owner]; chunk < chunkOffsets[owner + 1]; ++chunk)
                {
                    force += partialLoads[chunk][0];
                    torque += partialLoads[chunk][1];
                }
                torque += cross(center - load.torqueCenter_, force);
                load.force_ = (first ? Vec3{} : load.force_) + weight * force;
                load.torque_ = (first ? Vec3{} : load.torque_) + weight * torque;
                load.wallMotionTime_ = exchangeStartTime;
                load.sampleTime_ = endTime;
            }).wait_and_throw();
        }
#endif

        /// Next start or layer crossing, measured from the uninterrupted native clock.
        Real nextJetEvent() const
        {
            Real event = std::numeric_limits<Real>::infinity();
            for (const auto& inlet : inlets_)
            {
                event = std::min(event, inlet.nextEventTime());
            }
            return event;
        }

        /// Release whole layers on the fluid clock. Native injection would wait for a strict position
        /// crossing and recycle an existing row, changing both release time and initial fluid history.
        void injectJetParticles(Real time)
        {
            for (auto& inlet : inlets_)
            {
                if (time < inlet.nextEventTime())
                {
                    continue;
                }
                if (!inlet.layerStarts_.empty())
                {
                    ++inlet.releasedLayers_;
                }
                const auto target = std::min(inlet.layerCount_, inlet.releasedLayers_ + inlet.bufferLayers_);
                const auto newCount = (target - inlet.layerStarts_.size()) * inlet.section_.size();
                if (newCount == 0)
                {
                    continue;
                }
                const auto oldCount = fluidRows_->TotalRealParticles();
                if (newCount >= fluidRows_->ParticlesBound() - oldCount)
                {
                    throw std::length_error("The reserved SPH inlet rows are exhausted.");
                }

                const auto firstLayer = inlet.layerStarts_.size();
                for (auto layer = firstLayer; layer < target; ++layer)
                {
                    inlet.layerStarts_.push_back(oldCount + (layer - firstLayer) * inlet.section_.size());
                }
#if FUNDEMGAMMA_SPH_HAS_GPU
                if (gpuQueue_)
                {
                    inlet.launchInject(*gpuQueue_, *fluidRows_, properties_, gravity_, oldCount, firstLayer, time,
                                       config_.kernelCorrection_);
                }
                else
#endif
                {
                    // Initialize all native columns, including the history used in force-prior differencing.
                    const Real spacing = properties_.spacing_;
                    SPHFastStartFluidRow particle;
                    particle.velocity_ = inlet.velocity_;
                    particle.density_ = properties_.referenceDensity_;
                    particle.compression_ = 1;
                    particle.volume_ = particle.referenceVolume_ = spacing * spacing * spacing;
                    particle.mass_ = particle.volume_ * particle.density_;
                    particle.forcePrior_ = particle.gravityForce_ = particle.previousGravityForce_ =
                        particle.mass_ * gravity_;
                    particle.linearCorrectionMatrix_ = Mat3::identity();
                    std::vector<SPHFastStartFluidRow> newRows;
                    newRows.reserve(newCount);
                    for (auto layer = firstLayer; layer < target; ++layer)
                    {
                        const Real timeToOutlet = (layer + 0.5) * inlet.layerPeriod_ - (time - inlet.source_.startTime_);
                        for (const auto& point : inlet.section_)
                        {
                            particle.originalId_ = oldCount + newRows.size();
                            particle.position_ = point - timeToOutlet * inlet.velocity_;
                            newRows.push_back(particle);
                        }
                    }
                    visitFluidCheckpointColumns([&](const char* name, auto member)
                    {
                        restoreCheckpointColumn(*fluidRows_, newRows, CpuExecutionPolicy{}, name, member, oldCount);
                    }, config_.kernelCorrection_, properties_.surfaceTension_ > 0);
                }
                fluidRows_->svTotalRealParticles()->setValue(static_cast<SPH::UnsignedInt>(oldCount + newCount));
            }
        }

        /// CK sorts only evolving variables. Rebuild the inverse map for the prescribed inlet rows.
        void updateJetRowIndices()
        {
            if (inlets_.empty())
            {
                return;
            }
#if FUNDEMGAMMA_SPH_HAS_GPU
            if (gpuQueue_)
            {
                const auto count = fluidRows_->TotalRealParticles();
                if (count != 0)
                {
                    const GpuExecutionPolicy policy{};
                    const auto* ids = fluidRows_->getVariableByName<SPH::UnsignedInt>("OriginalID")->DelegatedData(policy);
                    auto* rows = fluidRows_->getVariableByName<SPH::UnsignedInt>("SortedID")->DelegatedData(policy);
                    gpuQueue_->parallel_for(sycl::range<1>(count), [=](sycl::id<1> index)
                    {
                        rows[ids[index[0]]] = static_cast<SPH::UnsignedInt>(index[0]);
                    }).wait_and_throw();
                }
                return;
            }
#endif
            auto* sorted = fluidRows_->ParticleSortedIds();
            for (SPH::UnsignedInt row = 0; row < fluidRows_->TotalRealParticles(); ++row)
            {
                sorted[originalId_[row]] = row;
            }
        }

        /// Prepares one acoustic step on the selected backend after validating the wall count.
        /// @param walls CPU wall motions at the acoustic start. GPU coupling uses its device interval.
        /// @param acousticLimit Native estimate already evaluated for the current fluid state [s].
        /// @param wallFraction Interpolation fraction at the current acoustic start on the GPU.
        /// @return The prepared acoustic step duration [s].
        Real prepareStep(const std::vector<WallMotion>& walls, Real acousticLimit = 0,
                         [[maybe_unused]] Real wallFraction = 0)
        {
            PendingAcousticStep step;
            step.startTime_ = published_.acceptedTime_;
#if FUNDEMGAMMA_SPH_HAS_GPU
            if (!gpuQueue_)
#endif
            {
                step.ownerTorqueCenters_.reserve(walls.size());
                for (std::size_t index = 0; index < walls.size(); ++index)
                {
                    const auto& motion = fixedWallOwners_[index] ? initialWallMotions_[index] : walls[index];
                    step.ownerTorqueCenters_.push_back(motion.position_);
                }
            }

            try
            {
                return cpuArena_.execute([&]
                {
                    const Real untilInjection = nextJetEvent() - system_.svPhysicalTime().getValue();
                    if (fluidRows_->TotalRealParticles() == 0)
                    {
                        // Wait without running a reduction on an empty fluid body.
                        step.dt_ = untilInjection;
                        step.endTime_ = step.startTime_ + step.dt_;
                        advectionDt_ = step.dt_;
                        pending_ = std::move(step);
                        return pending_->dt_;
                    }
                    const bool newWindow = advectionElapsed_ == 0;
                    if (movingWall_)
                    {
                        // Both sides keep the geometry used by their neighbor lists for the whole window.
#if FUNDEMGAMMA_SPH_HAS_GPU
                        if (gpuQueue_)
                        {
                            launchUpdateMovingSamples(wallFraction, newWindow);
                        }
                        else
#endif
                        {
                            movingWall_->updateWallKinematics<true>(wallSamples_, walls, newWindow);
                        }
                    }
                    if (newWindow)
                    {
                        if (advectionStepIndex_ != 0 || !inlets_.empty())
                        {
                            refreshRelations();
                        }
                        else if (movingWall_)
                        {
                            // The first supplied wall pose may differ from the initialization pose.
                            movingWall_->refreshWallCellList();
                            movingWall_->refreshRelations();
                        }
                        dynamics_->compressionSummation_->exec();
                        dynamics_->regularizeDensity_->exec();
                        dynamics_->advectionSetup_->exec();
                        dynamics_->updateViscosity();
                        if (surfaceTension_)
                        {
                            surfaceTension_->computeSurfaceGradient();
                            for (auto* wall : {fixedWall_.get(), movingWall_.get()})
                            {
                                if (wall)
                                {
                                    surfaceTension_->addWallSupport(wall->fluidToWall(), wall->particles());
                                }
                            }
                            for (const auto& inlet : inlets_)
                            {
                                // Jet validation guarantees a positive speed.
                                const auto axis = toSphinxsysVector(inlet.velocity_ / inlet.source_.speed_);
                                for (auto layer = inlet.releasedLayers_; layer < inlet.layerStarts_.size(); ++layer)
                                {
                                    surfaceTension_->constrainInlet(
                                        inlet.layerStarts_[layer], inlet.section_.size(), axis);
                                }
                            }
                            surfaceTension_->computeSurfaceNormal();
                            surfaceTension_->computeSurfaceTensionForce();
                        }
                        // The new forces can shorten the acoustic limit but do not update velocity.
                        step.dt_ = dynamics_->estimateTimeSteps(&advectionDt_);
                        if (!(advectionDt_ > 0))
                        {
                            throw std::runtime_error("The SPHinXsys advection window must be positive.");
                        }
                        if (surfaceTension_)
                        {
                            advectionDt_ = std::min(advectionDt_, surfaceTension_->timeStepLimit());
                        }
                    }
                    else
                    {
                        step.dt_ = acousticLimit == 0 ? dynamics_->estimateTimeSteps() : acousticLimit;
                    }
                    Real speedBound = 0;
#if FUNDEMGAMMA_SPH_HAS_GPU
                    if (gpuQueue_)
                    {
                        speedBound = maximumWallSpeed_ ? maximumWallSpeed_[0] : 0;
                    }
                    else
#endif
                    if (movingWall_)
                    {
                        for (std::size_t owner = 0; owner < walls.size(); ++owner)
                        {
                            if (!fixedWallOwners_[owner])
                            {
                                const auto& wall = walls[owner];
                                speedBound = std::max(speedBound, norm(wall.linearVelocity_) +
                                                                norm(wall.angularVelocity_) * wallRadii_[owner]);
                            }
                        }
                    }
                    const Real h = properties_.smoothingLength_;
                    if (config_.referenceVelocity_ == 0)
                    {
                        // A quiescent start under gravity otherwise gives an effectively infinite window.
                        speedBound = std::max(speedBound, std::sqrt(h * norm(gravity_)));
                    }
                    if (speedBound > 0)
                    {
                        // A positive speed bounds the displacement of the fastest rotating wall sample.
                        const Real motionLimit = k_advectionCfl * h / speedBound;
                        step.dt_ = std::min(step.dt_, motionLimit);
                        // A wall can accelerate mid-window. Keep a pending checkpoint's end after the
                        // elapsed time and commit the window as soon as the next substep is accepted.
                        const Real earliestEnd =
                            std::nextafter(advectionElapsed_, std::numeric_limits<Real>::infinity());
                        advectionDt_ = std::min(advectionDt_, std::max(motionLimit, earliestEnd));
                    }
                    else if (newWindow && config_.referenceVelocity_ == 0 && advectionStepIndex_ == 0)
                    {
                        advectionDt_ = std::min(advectionDt_, step.dt_);
                    }
                    if (surfaceTension_)
                    {
                        // Only clip to the capillary deadline. A wall can shorten a native window mid-step.
                        step.dt_ = std::min(step.dt_, surfaceTension_->timeStepLimit() - advectionElapsed_);
                    }
                    step.dt_ = std::min(step.dt_, untilInjection);
                    step.endTime_ = step.startTime_ + step.dt_;
                    if (!isFinite(step.endTime_) || !(step.endTime_ > step.startTime_))
                    {
                        throw std::runtime_error("The SPHinXsys acoustic step cannot advance the fluid clock.");
                    }
                    pending_ = std::move(step);
                    return pending_->dt_;
                });
            }
            catch (...)
            {
                failed_ = true;
                throw;
            }
        }

        /// Consume the prepared acoustic step and return its accepted endpoint [s].
        /// @param DEMEndpointTime Latest DEM time permitted for this acoustic step [s].
        /// @param exchangeStartTime Origin of the device wall impulse integration [s].
        Real acceptStep(Real DEMEndpointTime, [[maybe_unused]] Real exchangeStartTime)
        {
            const auto& step = *pending_;
            const Real endTime = step.endTime_;
            if (!isFinite(DEMEndpointTime) || DEMEndpointTime < published_.DEMEndpointTime_ ||
                endTime > DEMEndpointTime)
            {
                throw std::invalid_argument("The pending SPHinXsys step does not fit the current DEM endpoint.");
            }

            try
            {
                return cpuArena_.execute([&]
                {
                    const bool hasFluid = fluidRows_->TotalRealParticles() != 0;
                    if (hasFluid)
                    {
#if FUNDEMGAMMA_SPH_HAS_GPU
                        if (gpuQueue_)
                        {
                            try
                            {
                                // Only a new advection window changes the fluid neighbor geometry.
                                if (advectionElapsed_ == 0)
                                {
                                    dynamics_->gpuAcousticStep_->setNotNewlyUpdated();
                                }
                                dynamics_->gpuAcousticStep_->exec(step.dt_);
                            }
                            catch (...)
                            {
                                // Drain sibling submissions before a failed step can release its buffers.
                                gpuQueue_->wait();
                                throw;
                            }
                        }
                        else
#endif
                        {
                            dynamics_->firstAcousticHalf_->exec(step.dt_);
                            for (auto& inlet : inlets_)
                            {
                                inlet.updateVelocity(fluidRows_->ParticleSortedIds());
                            }
                            dynamics_->secondAcousticHalf_->exec(step.dt_);
                        }
                    }
#if FUNDEMGAMMA_SPH_HAS_GPU
                    if (deviceWallLoads_)
                    {
                        launchAccumulateWallLoads(step, exchangeStartTime, DEMEndpointTime);
                    }
                    else
#endif
                    {
                        collectWallLoads(candidateWallLoads_, step);
                    }
                    auto& nativeTime = system_.svPhysicalTime();
                    const Real event = nextJetEvent();
                    const Real end = nativeTime.getValue() + step.dt_;
                    const Real roundoff = 16 * std::numeric_limits<Real>::epsilon() * end;
                    const bool injectionDue = event <= end + roundoff;
                    nativeTime.setValue(injectionDue ? event : end);
                    advectionElapsed_ += step.dt_;
                    const bool positionCommitted = injectionDue || advectionElapsed_ >= advectionDt_ ||
                        (surfaceTension_ && advectionElapsed_ + roundoff >= surfaceTension_->timeStepLimit());
                    if (positionCommitted)
                    {
                        if (hasFluid)
                        {
                            dynamics_->updatePosition_->exec();
                            ++advectionStepIndex_;
                        }
                        advectionElapsed_ = 0;
                        if (injectionDue)
                        {
                            injectJetParticles(event);
                        }
                        if (hasFluid && advectionStepIndex_ % k_sortInterval == 0)
                        {
                            dynamics_->sort_->exec();
                            updateJetRowIndices();
                        }
                    }
                    else if (!hasFluid)
                    {
                        advectionElapsed_ = 0;
                    }
#if FUNDEMGAMMA_SPH_HAS_GPU
                    if (deviceWallLoads_)
                    {
                        if (endTime == DEMEndpointTime)
                        {
                            deviceWallLoads_.swap(deviceAccumulatedLoads_);
                            devicePreviousMotions_.swap(deviceCurrentMotions_);
                            wallSnapshotDirty_ = true;
                        }
                    }
                    else
#endif
                    {
                        published_.wallLoads_.swap(candidateWallLoads_);
                    }
                    published_.DEMEndpointTime_ = DEMEndpointTime;
                    published_.acceptedTime_ = endTime;
                    if (positionCommitted)
                    {
                        published_.positionCommitTime_ = endTime;
                    }
                    fluidSnapshotDirty_ = true;
                    pending_.reset();
                    return endTime;
                });
            }
            catch (...)
            {
                failed_ = true;
                throw;
            }
        }

        /// Copy only the published wall reactions when a host observer requests them.
        const std::vector<WallLoad>& wallLoads()
        {
#if FUNDEMGAMMA_SPH_HAS_GPU
            if (wallSnapshotDirty_)
            {
                requireHealthy();
                published_.wallLoads_.resize(initialWallMotions_.size());
                SPH::copyFromDevice(published_.wallLoads_.data(), deviceWallLoads_.get(), published_.wallLoads_.size());
                wallSnapshotDirty_ = false;
            }
#endif
            return published_.wallLoads_;
        }

        /// Download only the columns needed for a direct observation of a new fluid state.
        const SPHCouplingResult& result()
        {
            if (fluidSnapshotDirty_)
            {
                requireHealthy();
#if FUNDEMGAMMA_SPH_HAS_GPU
                if (gpuQueue_)
                {
                    // Before the first acoustic step preserve the exact input density.
                    const bool initial = advectionStepIndex_ == 0 && advectionElapsed_ == 0;
                    const GpuExecutionPolicy policy{};
                    fluidRows_->getVariableByName<SPH::UnsignedInt>("OriginalID")->prepareForOutput(policy);
                    fluidRows_->getVariableByName<SPH::Vecd>("Position")->prepareForOutput(policy);
                    fluidRows_->getVariableByName<SPH::Vecd>("Velocity")->prepareForOutput(policy);
                    fluidRows_->getVariableByName<SPH::Real>(initial ? "Density" : "Compression")->prepareForOutput(policy);
                }
#endif
            }
            return collectHostResult();
        }

        /// Publish the accepted snapshot from the already synchronized native fluid columns.
        const SPHCouplingResult& collectHostResult()
        {
            wallLoads();
            if (fluidSnapshotDirty_)
            {
                // WSL cannot read the native managed count while CUDA integrates the DEM. The
                // host schedule knows exactly which reserved rows are still inactive.
                std::size_t rowCount = fluidRows_->ParticlesBound();
                if (!inlets_.empty())
                {
                    --rowCount; // The native particle buffer retains one spare row.
                    for (const auto& inlet : inlets_)
                    {
                        rowCount -= (inlet.layerCount_ - inlet.layerStarts_.size()) * inlet.section_.size();
                    }
                }
                published_.fluid_.resize(rowCount);
                cpuArena_.execute([&] { collectFluidState(published_.fluid_); });
                fluidSnapshotDirty_ = false;
            }
            return published_;
        }

        void captureFastStart(SPHBackendFastStartData& data)
        {
            requireHealthy();
            SPHBackendFastStartData saved;
            saved.config_ = config_;
            for (const auto& inlet : inlets_)
            {
                saved.jets_.push_back(inlet.source_);
            }
            saved.properties_ = properties_;
            saved.gravity_ = gravity_;
            saved.wallSamples_ = wallSamples_;
            saved.initialWallMotions_ = initialWallMotions_;
            saved.pending_ = pending_;
            saved.nativeTime_ = system_.svPhysicalTime().getValue();
            saved.advectionTimeStep_ = advectionDt_;
            saved.advectionElapsed_ = advectionElapsed_;
            saved.advectionStepIndex_ = advectionStepIndex_;
            const std::size_t fluidCount = fluidRows_->TotalRealParticles();
            saved.fluid_.resize(fluidCount);
            visitFluidCheckpointColumns([&](const char* name, auto member)
            {
                captureCheckpointColumn(saved.fluid_, *fluidRows_, name, member);
            }, config_.kernelCorrection_, properties_.surfaceTension_ > 0);
            // Capturing the native columns has already synchronized their host data. A prepared
            // step retains the cached accepted snapshot even if its native density has changed.
            saved.published_ = collectHostResult();
            // Only the initial non-jet window reuses existing relations at zero elapsed time.
            // A prepared step owns its relations even when no acoustic step has yet been accepted.
            const bool keepNeighbors = fluidCount > 0 &&
                (pending_ || advectionElapsed_ > 0 || (advectionStepIndex_ == 0 && inlets_.empty()));
            captureCheckpointRelation(saved.innerRelation_, dynamics_->inner_, fluidCount, keepNeighbors);
            if (fixedWall_)
            {
                fixedWall_->captureFastStart(saved.fixedWall_, fluidCount, keepNeighbors);
            }
            if (movingWall_)
            {
                movingWall_->captureFastStart(saved.movingWall_, fluidCount, keepNeighbors);
            }
            data = std::move(saved);
        }

    private:
        friend class SPHBackend;

        /// Restore the saved particle order and neighbor lists before continuing the open window.
        /// @tparam t_policy Native particle and relation storage policy.
        template <class t_policy>
        void restoreFastStart(const SPHBackendFastStartData& saved, t_policy policy)
        {
            visitFluidCheckpointColumns([&](const char* name, auto member)
            {
                restoreCheckpointColumn(*fluidRows_, saved.fluid_, policy, name, member);
            }, config_.kernelCorrection_, properties_.surfaceTension_ > 0);
            restoreCheckpointRelation(dynamics_->inner_, saved.innerRelation_, policy);
            if (fixedWall_)
            {
                fixedWall_->restoreFastStart(saved.fixedWall_, policy);
                // Subsequent native relation refreshes reuse the fixed group's cell list.
                fixedWall_->refreshWallCellList();
            }
            if (movingWall_)
            {
                movingWall_->restoreFastStart(saved.movingWall_, policy);
                dynamics_->fluidCellListUpdate_->exec();
            }
            updateJetRowIndices();
            published_ = saved.published_;
            // Older checkpoints may have published a mid-step pressure alongside endpoint density.
            for (auto& row : published_.fluid_)
            {
                row.pressure_ = equationOfState_->getPressure(row.density_);
            }
            fluidSnapshotDirty_ = false;
            published_.wallLoads_.reserve(initialWallMotions_.size());
            pending_ = saved.pending_;
            system_.svPhysicalTime().setValue(saved.nativeTime_);
            advectionDt_ = saved.advectionTimeStep_;
            advectionElapsed_ = saved.advectionElapsed_;
            advectionStepIndex_ = saved.advectionStepIndex_;
        }

        void requireHealthy() const
        {
            if (failed_)
            {
                throw std::logic_error("The SPHinXsys backend failed during a native step and cannot resume.");
            }
        }

        /// Refresh the fluid and moving-wall cell lists. The fixed list is built once at startup or restore.
        void refreshRelations()
        {
            dynamics_->fluidCellListUpdate_->exec();
            if (movingWall_)
            {
                movingWall_->refreshWallCellList();
            }
            dynamics_->updateInner_->exec();
            for (auto* wall : {fixedWall_.get(), movingWall_.get()})
            {
                if (wall)
                {
                    wall->refreshRelations();
                }
            }
        }

        void collectFluidState(std::vector<FluidState>& rows) const
        {
            // Compression follows the native sort, unlike transient density and half-step pressure.
            const bool initial = advectionStepIndex_ == 0 && advectionElapsed_ == 0;
            SPH::particle_for(CpuExecutionPolicy{}, SPH::IndexRange(0, rows.size()), [&](std::size_t row)
            {
                const auto id = static_cast<std::size_t>(originalId_[row]);
                const Real density = initial ? density_[row] : compression_[row] * properties_.referenceDensity_;
                rows[id] = {id, fromSphinxsysVector(position_[row]), fromSphinxsysVector(velocity_[row]),
                            density, equationOfState_->getPressure(density)};
            });
            for (std::size_t index = 0; index < inlets_.size(); ++index)
            {
                const auto& inlet = inlets_[index];
                for (std::size_t layer = 0; layer < inlet.layerStarts_.size(); ++layer)
                {
                    const auto start = inlet.layerStarts_[layer];
                    for (std::size_t point = 0; point < inlet.section_.size(); ++point)
                    {
                        auto& row = rows[start + point];
                        row.jetIndex_ = static_cast<int>(index);
                        row.isJetInlet_ = layer >= inlet.releasedLayers_;
                    }
                }
            }
        }

        void collectWallLoads(std::vector<WallLoad>& loads, const PendingAcousticStep& step) const
        {
            loads.resize(step.ownerTorqueCenters_.size());
            for (std::size_t owner = 0; owner < loads.size(); ++owner)
            {
                loads[owner] = {{}, {}, step.ownerTorqueCenters_[owner], step.endTime_, step.startTime_};
            }
            for (const auto* wall : {fixedWall_.get(), movingWall_.get()})
            {
                if (wall)
                {
                    wall->accumulateLoads(loads, wallSamples_);
                }
            }
        }

        SPH::BoundingBoxd bounds_;
        SPHSystemWithoutDomainOutput system_;
        SPH::FluidBody fluid_;
        FluidConfig config_;
        FluidProperties properties_;
        Vec3 gravity_;
        std::vector<WallSample> wallSamples_;
        std::vector<WallMotion> initialWallMotions_;
        std::vector<bool> fixedWallOwners_; ///< Fixed owners keep the torque center from initialWallMotions_.
        std::vector<JetInlet> inlets_;
        std::vector<Real> wallRadii_; ///< Largest sample lever arm of each moving owner [m].
        std::unique_ptr<WallParticleGroup> fixedWall_;
        std::unique_ptr<WallParticleGroup> movingWall_;
        std::unique_ptr<FluidDynamics> dynamics_;
        std::unique_ptr<detail::SPHSurfaceTension> surfaceTension_;
        SPH::BaseParticles* fluidRows_{};
        const SPH::UnsignedInt* originalId_{};
        const SPH::Vecd* position_{};
        SPH::Vecd* velocity_{};
        SPH::Real* density_{};
        SPH::Real* compression_{};
        SPH::WeaklyCompressibleFluid* equationOfState_{};
        SPHCouplingResult published_;
        std::vector<WallLoad> candidateWallLoads_;
#if FUNDEMGAMMA_SPH_HAS_GPU
        sycl::queue* gpuQueue_{nullptr}; ///< Borrowed only by a device-backed simulation.
        DeviceArray<SPHFastStartBinding> deviceBindings_{nullptr, SPH::freeDeviceData<SPHFastStartBinding>};
        std::size_t wallChunkCount_{}; ///< Number of fixed and moving wall sample chunks.
        DeviceArray<std::size_t> deviceWallChunkOffsets_{nullptr, SPH::freeDeviceData<std::size_t>};
        /// Owner index and half-open range in the corresponding native wall table.
        DeviceArray<std::array<std::size_t, 3>> deviceWallChunks_{nullptr, SPH::freeDeviceData<std::array<std::size_t, 3>>};
        /// Partial force and torque about the owner's acoustic start position.
        DeviceArray<std::array<Vec3, 2>> deviceWallChunkLoads_{nullptr, SPH::freeDeviceData<std::array<Vec3, 2>>};
        DeviceArray<WallSample> deviceMovingSamples_{nullptr, SPH::freeDeviceData<WallSample>};
        DeviceArray<WallMotion> devicePreviousMotions_{nullptr, SPH::freeDeviceData<WallMotion>};
        DeviceArray<WallMotion> deviceCurrentMotions_{nullptr, SPH::freeDeviceData<WallMotion>};
        DeviceArray<Real> deviceWallRadii_{nullptr, SPH::freeDeviceData<Real>};
        DeviceArray<Real> maximumWallSpeed_{nullptr, SPH::freeDeviceData<Real>}; ///< Pinned wall speed bound [m/s].
        DeviceArray<WallLoad> deviceWallLoads_{nullptr, SPH::freeDeviceData<WallLoad>};
        DeviceArray<WallLoad> deviceAccumulatedLoads_{nullptr, SPH::freeDeviceData<WallLoad>};
        bool wallSnapshotDirty_{false}; ///< Published loads have not yet been requested on the host.
#endif
        bool fluidSnapshotDirty_{true};
        std::optional<PendingAcousticStep> pending_;
        SPH::Real advectionDt_{};
        SPH::Real advectionElapsed_{};
        std::size_t advectionStepIndex_{};
        bool failed_{};
    };

    SPHBackend::SPHBackend() = default;
    SPHBackend::~SPHBackend() = default;

    void SPHBackend::initialize(const FluidConfig& config,
                                const std::vector<FluidParticleInput>& fluid,
                                const std::vector<WallSample>& walls,
                                const std::vector<WallMotion>& initialWallMotions,
                                const Vec3& gravity,
                                Real timeOrigin,
                                int cpuThreadCount,
                                const std::vector<FluidJet>& jets)
    {
        if (impl_)
        {
            throw std::logic_error("The SPHinXsys backend has already been initialized.");
        }
        if (cpuThreadCount < 0)
        {
            throw std::invalid_argument("The SPHinXsys CPU thread count must be nonnegative.");
        }
        const auto properties = validateInitialInputs(
            config, fluid, walls, initialWallMotions, gravity, timeOrigin, !jets.empty());
        const std::scoped_lock lock(nativeInitialization);
        initializeSphinxsysIO();
        impl_ = std::make_unique<Impl>(CpuExecutionPolicy{}, config, properties, fluid, walls, initialWallMotions, gravity, timeOrigin,
                                      cpuThreadCount, jets);
    }

#if FUNDEMGAMMA_SPH_HAS_GPU
    bool SPHBackend::isGpu() const noexcept
    {
        return impl_ && impl_->gpuQueue_ != nullptr;
    }

    void SPHBackend::validateGpuDevice()
    {
        const std::scoped_lock lock(nativeInitialization);
        int deviceId = -1;
        CUcontext context = nullptr;
        if (cudaGetDevice(&deviceId) != cudaSuccess || cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context)
        {
            throw std::runtime_error("Cannot identify the CUDA context selected for DEM.");
        }

        auto& queue = SPH::execution::execution_instance.getQueue();
        const auto device = queue.get_device();
        constexpr auto k_cudaBackend = sycl::backend::ext_oneapi_cuda;
        if (queue.get_backend() != k_cudaBackend || !device.has(sycl::aspect::fp64) ||
            !device.has(sycl::aspect::usm_device_allocations) || !device.has(sycl::aspect::usm_shared_allocations) ||
            !device.has(sycl::aspect::usm_host_allocations))
        {
            throw std::runtime_error("SPH GPU execution requires an NVIDIA SYCL device with FP64 and host, device and shared USM.");
        }
        CUcontext queueContext = nullptr;
        CUcontext activeContext = nullptr;
        if (sycl::get_native<k_cudaBackend>(device) != deviceId ||
            cuStreamGetCtx(sycl::get_native<k_cudaBackend>(queue), &queueContext) != CUDA_SUCCESS ||
            queueContext != context ||
            cuCtxGetCurrent(&activeContext) != CUDA_SUCCESS || activeContext != context)
        {
            throw std::runtime_error("SPH GPU execution requires SYCL and DEM to use the same CUDA device and context.");
        }
    }

    void SPHBackend::initializeGpu(
        const FluidConfig& config,
        const std::vector<FluidParticleInput>& fluid,
        const std::vector<WallSample>& walls,
        const std::vector<WallMotion>& initialWallMotions,
        const Vec3& gravity,
        const std::vector<SPHFastStartBinding>& bindings,
        const std::vector<FluidJet>& jets,
        Real timeOrigin)
    {
        const auto properties = validateInitialInputs(
            config, fluid, walls, initialWallMotions, gravity, timeOrigin, !jets.empty());
        const std::scoped_lock lock(nativeInitialization);
        initializeSphinxsysIO();
        auto backend = std::make_unique<Impl>(GpuExecutionPolicy{}, config, properties, fluid, walls,
                                              initialWallMotions, gravity, timeOrigin, 1, jets);
        backend->bindDeviceWalls(bindings, initialWallMotions);
        impl_ = std::move(backend);
    }

    void SPHBackend::restoreFastStartGpu(const SPHFastStartData& data)
    {
        // readFastStartExtension already validated the native state before shifting the DEM time origin.
        const auto& saved = data.backend_;
        const std::scoped_lock lock(nativeInitialization);
        initializeSphinxsysIO();
        auto backend = std::make_unique<Impl>(
            GpuExecutionPolicy{}, saved.config_, saved.properties_, std::vector<FluidParticleInput>{},
            saved.wallSamples_, saved.initialWallMotions_, saved.gravity_,
            saved.published_.acceptedTime_, 1, saved.jets_, &saved);
        backend->bindDeviceWalls(data.wallBindings_, data.previousWallMotions_);
        impl_ = std::move(backend);
    }

    const WallLoad* SPHBackend::deviceWallLoads() const
    {
        return impl_->deviceWallLoads_.get();
    }

    const SPHFastStartBinding* SPHBackend::deviceWallBindings() const
    {
        return impl_->deviceBindings_.get();
    }

    void SPHBackend::launchCaptureWallInterval(const Vec3* positions, const Quaternion* orientations, Real duration)
    {
        if (!impl_->devicePreviousMotions_)
        {
            return;
        }

        // The DEM stream has finished writing the borrowed CUDA columns. Only the global
        // displacement bound returns to the host scheduler, once per exchange.
        const auto* previous = impl_->devicePreviousMotions_.get();
        auto* current = impl_->deviceCurrentMotions_.get();
        const auto* bindings = impl_->deviceBindings_.get();
        const auto* radii = impl_->deviceWallRadii_.get();
        const auto* loads = impl_->deviceWallLoads_.get();
        auto* maximum = impl_->maximumWallSpeed_.get();
        const auto count = impl_->initialWallMotions_.size();
        // A single group covers all owners in strides and publishes the scalar directly to pinned memory.
        constexpr std::size_t k_groupSize = 128;
        const sycl::nd_range<1> work{k_groupSize, k_groupSize};
        impl_->gpuQueue_->parallel_for(work, [=](sycl::nd_item<1> item)
        {
            const auto lane = item.get_local_linear_id();
            Real speedBound = 0;
            for (auto owner = lane; owner < count; owner += k_groupSize)
            {
                if (!bindings[owner].moving_)
                {
                    continue;
                }
                const auto row = bindings[owner].levelSetRow_;
                auto& motion = current[owner];
                motion.position_ = positions[row];
                motion.orientation_ = orientations[row];
                const auto& load = loads[owner];
                computeWallIntervalMotion(motion, previous[owner], duration, load.sampleTime_ - load.wallMotionTime_);
                const Real speed = norm(motion.linearVelocity_) + norm(motion.angularVelocity_) * radii[owner];
                speedBound = sycl::max(speedBound, speed);
            }
            speedBound = sycl::reduce_over_group(item.get_group(), speedBound, sycl::maximum<Real>{});
            if (lane == 0)
            {
                maximum[0] = speedBound;
            }
        }).wait_and_throw();
    }

    void SPHBackend::downloadWallMotions(std::vector<WallMotion>& motions) const
    {
        if (impl_->devicePreviousMotions_)
        {
            SPH::copyFromDevice(motions.data(), impl_->devicePreviousMotions_.get(), motions.size());
        }
    }
#endif

    bool SPHBackend::isInitialized() const noexcept { return static_cast<bool>(impl_); }

    Real SPHBackend::prepareAcousticStep(const std::vector<WallMotion>& walls)
    {
        if (!impl_)
        {
            throw std::logic_error("Initialize the SPHinXsys backend before preparing a step.");
        }
        impl_->requireHealthy();
        if (impl_->pending_)
        {
            throw std::logic_error("Accept the pending SPHinXsys acoustic step before preparing another.");
        }
        if (walls.size() != impl_->initialWallMotions_.size())
        {
            throw std::invalid_argument("A SPHinXsys step requires one motion per configured wall owner.");
        }
        if (impl_->advectionElapsed_ == 0)
        {
            // Standalone callers may leave a step pending. Preserve the accepted density before regularization.
            impl_->result();
        }
        return impl_->prepareStep(walls);
    }

    Real SPHBackend::acousticTimeStep() const
    {
        if (impl_->pending_)
        {
            return impl_->pending_->dt_;
        }
        const Real untilInjection = impl_->nextJetEvent() - impl_->system_.svPhysicalTime().getValue();
        if (impl_->fluidRows_->TotalRealParticles() == 0)
        {
            return untilInjection;
        }
        const Real limit = impl_->cpuArena_.execute([&] { return impl_->dynamics_->estimateTimeSteps(); });
        if (impl_->surfaceTension_)
        {
            const Real remaining = impl_->surfaceTension_->timeStepLimit() - impl_->advectionElapsed_;
            return std::min({limit, untilInjection, remaining});
        }
        return std::min(limit, untilInjection);
    }

    Real SPHBackend::advanceCouplingStep(
        const std::vector<WallMotion>& walls, Real DEMEndpointTime, Real acousticLimit, Real demTimeStep,
        Real exchangeStartTime)
    {
        if (!impl_->pending_)
        {
            // The solver enters only positive exchange intervals.
            const Real fraction = (acceptedTime() - exchangeStartTime) / (DEMEndpointTime - exchangeStartTime);
            impl_->prepareStep(walls, acousticLimit, fraction);
        }
        auto& step = *impl_->pending_;
        Real remaining = DEMEndpointTime - step.startTime_;
        const Real roundoff = 8 * std::numeric_limits<Real>::epsilon() *
                              std::max({std::abs(DEMEndpointTime), std::abs(step.startTime_),
                                        impl_->system_.svPhysicalTime().getValue(), step.dt_});
        if (!impl_->inlets_.empty())
        {
            // A restart resets DEM time, but not the inlet clock. Reconstruct whole positive DEM steps
            // before clipping, so equivalent subtractions at different time origins use the same dt.
            const Real aligned = std::round(remaining / demTimeStep) * demTimeStep;
            if (aligned > 0 && std::abs(remaining - aligned) <= roundoff)
            {
                remaining = aligned;
            }
        }
        if (step.dt_ >= remaining - roundoff)
        {
            // Snap only the clock at a rounding tie. A shorter last step uses the actual remaining duration.
            if (step.dt_ > remaining + roundoff)
            {
                step.dt_ = remaining;
            }
            step.endTime_ = DEMEndpointTime;
        }
        return impl_->acceptStep(DEMEndpointTime, exchangeStartTime);
    }

    void SPHBackend::publishCouplingLoads(std::vector<WallLoad>& loads)
    {
        impl_->published_.wallLoads_.swap(loads);
    }

    std::optional<Real> SPHBackend::preparedAcousticTimeStep() const noexcept
    {
        if (impl_ && !impl_->failed_ && impl_->pending_)
        {
            return impl_->pending_->dt_;
        }
        return std::nullopt;
    }

    void SPHBackend::advancePreparedStep(Real DEMEndpointTime)
    {
        if (!impl_)
        {
            throw std::logic_error("Initialize the SPHinXsys backend before advancing a step.");
        }
        impl_->requireHealthy();
        if (!impl_->pending_)
        {
            throw std::logic_error("Prepare a SPHinXsys acoustic step before advancing it.");
        }
        impl_->acceptStep(DEMEndpointTime, impl_->pending_->startTime_);
    }

    Real SPHBackend::acceptedTime() const
    {
        if (!impl_)
        {
            throw std::logic_error("Initialize the SPHinXsys backend before reading its accepted time.");
        }
        return impl_->published_.acceptedTime_;
    }

    const std::vector<WallLoad>& SPHBackend::wallLoads() const
    {
        if (!impl_)
        {
            throw std::logic_error("Initialize the SPHinXsys backend before reading its wall loads.");
        }
        return impl_->wallLoads();
    }

    const SPHCouplingResult& SPHBackend::result() const
    {
        if (!impl_)
        {
            throw std::logic_error("Initialize the SPHinXsys backend before reading its accepted result.");
        }
        return impl_->result();
    }

    void SPHBackend::captureFastStart(SPHBackendFastStartData& data) const
    {
        if (!impl_)
        {
            throw std::logic_error("Initialize the SPHinXsys backend before capturing its fast-start state.");
        }
        impl_->captureFastStart(data);
    }

    void SPHBackend::validateFastStart(const SPHBackendFastStartData& data)
    {
        validateNativeCheckpoint(data);
    }

    void SPHBackend::restoreFastStart(const SPHBackendFastStartData& data, int cpuThreadCount)
    {
        if (impl_)
        {
            throw std::logic_error("Restore a SPHinXsys fast-start state on a fresh backend.");
        }
        if (cpuThreadCount < 0)
        {
            throw std::invalid_argument("The SPHinXsys CPU thread count must be nonnegative.");
        }
        validateFastStart(data);
        restoreValidatedFastStartCpu(data, cpuThreadCount);
    }

    void SPHBackend::restoreValidatedFastStartCpu(const SPHBackendFastStartData& data, int cpuThreadCount)
    {
        const std::scoped_lock lock(nativeInitialization);
        initializeSphinxsysIO();
        impl_ = std::make_unique<Impl>(
            CpuExecutionPolicy{}, data.config_, data.properties_, std::vector<FluidParticleInput>{},
            data.wallSamples_, data.initialWallMotions_, data.gravity_,
            data.published_.acceptedTime_, cpuThreadCount, data.jets_, &data);
    }
} // namespace fundem
