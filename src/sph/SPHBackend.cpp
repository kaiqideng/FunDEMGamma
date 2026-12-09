/// @file SPHBackend.cpp
#include "sph/SPHBackend.h"

#include "sph/wall/sphWallSampling.h"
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
#include <variant>

namespace fundem::detail
{
    struct ParticlePositionAndVolume
    {
        SPH::Vecd position;
        SPH::Real volume;
    };

    class ParticlePositionsAndVolumes;
} // namespace fundem::detail

namespace SPH
{
    /// Registers the supplied world positions and quadrature volumes with the native body.
    template <>
    class ParticleGenerator<BaseParticles, fundem::detail::ParticlePositionsAndVolumes>
        : public ParticleGenerator<BaseParticles>
    {
    public:
        ParticleGenerator(SPHBody& body,
                          BaseParticles& particles,
                          const std::vector<fundem::detail::ParticlePositionAndVolume>& points)
            : ParticleGenerator<BaseParticles>(body, particles), points_(points)
        {
        }

    private:
        void prepareGeometricData() override
        {
            for (const auto& point : points_)
            {
                addPositionAndVolumetricMeasure(point.position, point.volume);
            }
        }

        const std::vector<fundem::detail::ParticlePositionAndVolume>& points_;
    };
} // namespace SPH

namespace fundem
{
    namespace
    {
        using CpuExecutionPolicy = SPH::execution::ParallelPolicy;
        static_assert(std::is_same_v<SPH::Real, double>, "The CPU SPHinXsys backend requires double precision.");
        using Riemann = SPH::AcousticRiemannSolverCK;
        using CellList = SPH::UpdateCellLinkedList<CpuExecutionPolicy, SPH::RealBody>;
        using ContactUpdate = SPH::UpdateRelation<CpuExecutionPolicy, SPH::Contact<>>;

        constexpr std::size_t k_sortInterval{100};
        constexpr Real k_unitTolerance{1e-8};
        // Matches the pinned SPHinXsys 3D dam break's blend toward identity for weak kernel support.
        constexpr Real k_linearCorrectionThreshold{0.5};
        static_assert(std::is_nothrow_swappable_v<SPHCouplingResult>);

        std::mutex nativeInitialization; ///< Serializes native process-wide setup and system construction.

        SPH::Vecd toSphinxsysVector(const Vec3& value) { return {value.x, value.y, value.z}; }
        Vec3 fromSphinxsysVector(const SPH::Vecd& value) { return {value[0], value[1], value[2]}; }

        bool isPositiveFinite(Real value) noexcept
        {
            return value > 0 && isFinite(value);
        }

        bool isInsideDomain(const Vec3& position, const FluidConfig& config) noexcept
        {
            const auto& lower = config.domainMinimum;
            const auto& upper = config.domainMaximum;
            return position.x >= lower.x && position.x <= upper.x &&
                   position.y >= lower.y && position.y <= upper.y &&
                   position.z >= lower.z && position.z <= upper.z;
        }

        void validateWallMotions(const std::vector<WallMotion>& motions)
        {
            for (const auto& motion : motions)
            {
                const Real orientationNorm = normSquared(motion.orientation);
                if (!isFinite(motion.position) || !isFinite(orientationNorm) ||
                    std::abs(orientationNorm - 1) > k_unitTolerance || !isFinite(motion.linearVelocity) ||
                    !isFinite(motion.angularVelocity) || !isFinite(motion.linearAcceleration) ||
                    !isFinite(motion.angularAcceleration))
                {
                    throw std::invalid_argument("Invalid world kinematics for a SPHinXsys wall owner.");
                }
            }
        }

        void requireMatchingProperties(const FluidProperties& actual, const FluidProperties& expected,
                                       std::size_t particleIndex)
        {
            const std::array<std::pair<Real FluidProperties::*, const char*>, 5> fields{{
                {&FluidProperties::spacing, "spacing"},
                {&FluidProperties::smoothingLength, "smoothing length"},
                {&FluidProperties::referenceDensity, "reference density"},
                {&FluidProperties::soundSpeed, "sound speed"},
                {&FluidProperties::dynamicViscosity, "dynamic viscosity"},
            }};
            for (const auto& [member, name] : fields)
            {
                if (actual.*member != expected.*member)
                {
                    throw std::invalid_argument("SPH particle " + std::to_string(particleIndex) +
                                                " has a different " + name + " from SPH particle 0.");
                }
            }
        }

        FluidProperties validateInputs(const FluidConfig& config,
                                       const std::vector<FluidParticleInput>& fluid,
                                       const std::vector<WallSample>& walls,
                                       const std::vector<WallMotion>& initialWallMotions,
                                       const Vec3& gravity,
                                       Real timeOrigin)
        {
            const Vec3 extent = config.domainMaximum - config.domainMinimum;
            if (!isFinite(config.domainMinimum) || !isFinite(config.domainMaximum) || !isFinite(extent) ||
                extent.x <= 0 || extent.y <= 0 || extent.z <= 0 || !isFinite(gravity) ||
                !isFinite(config.referenceVelocity) || config.referenceVelocity < 0 || !isFinite(timeOrigin))
            {
                throw std::invalid_argument("SPHinXsys requires finite domain bounds, gravity, and time settings.");
            }
            if (fluid.empty() || fluid.size() > std::numeric_limits<SPH::UnsignedInt>::max() ||
                walls.size() > std::numeric_limits<SPH::UnsignedInt>::max())
            {
                throw std::invalid_argument("SPHinXsys requires a representable, nonempty fluid population.");
            }

            const FluidProperties properties = fluid.front().properties.value_or(config.defaultProperties);
            if (!isPositiveFinite(properties.spacing) || !isPositiveFinite(properties.smoothingLength) ||
                !isPositiveFinite(properties.referenceDensity) || !isPositiveFinite(properties.soundSpeed) ||
                !isFinite(properties.dynamicViscosity) || properties.dynamicViscosity < 0)
            {
                throw std::invalid_argument("Invalid material or adaptation parameters for the SPHinXsys fluid body.");
            }
            // The reference spacing was validated positive above.
            const Real smoothingRatio = properties.smoothingLength / properties.spacing;
            if (!isPositiveFinite(smoothingRatio))
            {
                throw std::invalid_argument("The SPHinXsys smoothing length to spacing ratio is unrepresentable.");
            }
            for (std::size_t index = 0; index < fluid.size(); ++index)
            {
                const auto& particle = fluid[index];
                requireMatchingProperties(particle.properties.value_or(config.defaultProperties), properties, index);
                if (!isInsideDomain(particle.position, config) || !isFinite(particle.velocity) ||
                    !isPositiveFinite(particle.mass) || !isPositiveFinite(particle.density))
                {
                    throw std::invalid_argument("Invalid initial state for SPH particle " + std::to_string(index) + '.');
                }
                // Both density denominators have been validated strictly positive and finite.
                if (!isPositiveFinite(particle.mass / properties.referenceDensity) ||
                    !isPositiveFinite(particle.mass / particle.density))
                {
                    throw std::invalid_argument("SPH particle " + std::to_string(index) + " has unrepresentable volume.");
                }
            }

            validateWallMotions(initialWallMotions);
            std::vector<std::optional<bool>> movingOwners(initialWallMotions.size());
            for (const auto& sample : walls)
            {
                const Real normalNorm = normSquared(sample.localNormal);
                if (sample.ownerIndex >= initialWallMotions.size() || !isFinite(sample.localPosition) ||
                    !isFinite(normalNorm) || std::abs(normalNorm - 1) > k_unitTolerance ||
                    !isPositiveFinite(sample.volume))
                {
                    throw std::invalid_argument("Invalid local SPHinXsys wall sample or owner index.");
                }
                auto& moving = movingOwners[sample.ownerIndex];
                if (moving && *moving != sample.moving)
                {
                    throw std::invalid_argument("SPHinXsys samples of a single owner must use the same motion mode.");
                }
                moving = sample.moving;

                Vec3 position, normal, velocity, acceleration;
                transformWallSample(
                    position, normal, velocity, acceleration, sample, initialWallMotions[sample.ownerIndex]);
                if (!isInsideDomain(position, config) || !isFinite(normal) ||
                    !isFinite(velocity) || !isFinite(acceleration))
                {
                    throw std::invalid_argument("Invalid initial world kinematics for a SPHinXsys wall sample.");
                }
            }
            return properties;
        }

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

        class WallParticleGroup
        {
        public:
            WallParticleGroup(
                SPH::SPHSystem& system,
                SPH::FluidBody& fluid,
                const SPH::BoundingBoxd& bounds,
                const std::vector<WallSample>& samples,
                const std::vector<WallMotion>& motions,
                std::vector<std::size_t> indices,
                bool moving,
                Real smoothingRatio)
                : sampleIndices_(std::move(indices)),
                  body_(system, SPH::makeShared<SPH::GeometricShapeBox>(bounds,
                          moving ? "MovingWalls" : "FixedWalls"))
            {
                body_.defineAdaptationRatios(smoothingRatio);
                body_.defineMatterMaterial<SPH::Solid>();
                std::vector<detail::ParticlePositionAndVolume> points;
                points.reserve(sampleIndices_.size());
                for (const auto index : sampleIndices_)
                {
                    const auto& sample = samples[index];
                    const auto& motion = motions[sample.ownerIndex];
                    const Vec3 position = motion.position + rotateUnit(motion.orientation, sample.localPosition);
                    points.push_back({toSphinxsysVector(position), sample.volume});
                }
                particles_ = &body_.generateParticles<SPH::BaseParticles, detail::ParticlePositionsAndVolumes>(points);
                position_ = particles_->getVariableDataByName<SPH::Vecd>("Position");
                normal_ = particles_->registerStateVariableData<SPH::Vecd>("NormalDirection");
                velocity_ = particles_->registerStateVariableData<SPH::Vecd>("Velocity");
                acceleration_ = particles_->registerStateVariableData<SPH::Vecd>("Acceleration");
                if (moving)
                {
                    updateWallKinematics<true>(samples, motions);
                }
                else
                {
                    updateWallKinematics<false>(samples, motions);
                }

                fluidToWall_ = std::make_unique<SPH::Contact<>>(fluid, body_);
                wallToFluid_ = std::make_unique<SPH::Contact<>>(body_, fluid);
                cellList_ = std::make_unique<CellList>(body_);
                updateFluidToWall_ = std::make_unique<ContactUpdate>(*fluidToWall_);
                updateWallToFluid_ = std::make_unique<ContactUpdate>(*wallToFluid_);
            }

            SPH::Contact<>& fluidToWall() { return *fluidToWall_; }
            SPH::Contact<>& wallToFluid() { return *wallToFluid_; }

            void bindForceFields()
            {
                force_ = particles_->registerStateVariableData<SPH::Vecd>("Force");
                forcePrior_ = particles_->getVariableDataByName<SPH::Vecd>("ForcePrior");
            }

            /// Updates native sample geometry and kinematics for a uniformly fixed or moving wall group.
            /// @tparam t_moving Whether to use the owner's velocity and acceleration.
            /// @param samples Original samples addressed by the group's row indices.
            /// @param motions Sampled world kinematics indexed by wall owner.
            template <bool t_moving>
            void updateWallKinematics(const std::vector<WallSample>& samples, const std::vector<WallMotion>& motions)
            {
                SPH::particle_for(CpuExecutionPolicy{}, SPH::IndexRange(0, sampleIndices_.size()), [&](std::size_t row)
                {
                    const auto& sample = samples[sampleIndices_[row]];
                    Vec3 position, normal, velocity, acceleration;
                    transformWallSample(position, normal, velocity, acceleration, sample, motions[sample.ownerIndex]);
                    position_[row] = toSphinxsysVector(position);
                    normal_[row] = toSphinxsysVector(normal);
                    if constexpr (t_moving)
                    {
                        velocity_[row] = toSphinxsysVector(velocity);
                        acceleration_[row] = toSphinxsysVector(acceleration);
                    }
                    else
                    {
                        velocity_[row].setZero();
                        acceleration_[row].setZero();
                    }
                });
            }

            /// Rebuilds this wall group's cell list at its configured update frequency.
            void refreshCellList()
            {
                cellList_->exec();
            }

            void refreshRelations()
            {
                updateFluidToWall_->exec();
                updateWallToFluid_->exec();
            }

            void accumulateLoads(std::vector<WallLoad>& loads, const std::vector<WallSample>& samples) const
            {
                for (std::size_t row = 0; row < sampleIndices_.size(); ++row)
                {
                    auto& load = loads[samples[sampleIndices_[row]].ownerIndex];
                    const SPH::Vecd force = force_[row] + forcePrior_[row];
                    const SPH::Vecd arm = position_[row] - toSphinxsysVector(load.torqueCenter);
                    load.force += fromSphinxsysVector(force);
                    load.torque += fromSphinxsysVector(arm.cross(force));
                }
            }

        private:
            std::vector<std::size_t> sampleIndices_;
            SPH::SolidBody body_;
            SPH::BaseParticles* particles_{};
            SPH::Vecd* position_{};
            SPH::Vecd* normal_{};
            SPH::Vecd* velocity_{};
            SPH::Vecd* acceleration_{};
            const SPH::Vecd* force_{};
            const SPH::Vecd* forcePrior_{};
            std::unique_ptr<SPH::Contact<>> fluidToWall_;
            std::unique_ptr<SPH::Contact<>> wallToFluid_;
            std::unique_ptr<CellList> cellList_;
            std::unique_ptr<ContactUpdate> updateFluidToWall_;
            std::unique_ptr<ContactUpdate> updateWallToFluid_;
        };

        using LinearCorrectionMatrix = SPH::InteractionDynamicsCK<
            CpuExecutionPolicy, SPH::LinearCorrectionMatrix<SPH::Inner<SPH::WithUpdate>>>;

        template <class t_correction>
        class FluidInteractions
        {
            static constexpr bool k_linear = std::is_same_v<t_correction, SPH::LinearCorrectionCK>;
            using CorrectionMatrix = std::conditional_t<k_linear, LinearCorrectionMatrix, std::monostate>;

        public:
            explicit FluidInteractions(SPH::Inner<>& inner)
                : correctionMatrix_(makeCorrectionMatrix(inner)), firstAcousticHalf_(inner),
                  secondAcousticHalf_(inner), viscosity_(inner)
            {
            }

            void addWall(WallParticleGroup& wall)
            {
                auto& contact = wall.fluidToWall();
                if constexpr (k_linear)
                {
                    correctionMatrix_.template addPostContactInteraction<>(contact);
                }
                firstAcousticHalf_.template addPostContactInteraction<SPH::Wall, Riemann, t_correction>(contact);
                secondAcousticHalf_.template addPostContactInteraction<SPH::Wall, Riemann, t_correction>(contact);
                viscosity_.template addPostContactInteraction<SPH::Wall, SPH::Viscosity, t_correction>(contact);
            }

            void addWallReaction(WallParticleGroup& wall)
            {
                auto& contact = wall.wallToFluid();
                secondAcousticHalf_.template addGeneralPostInteraction<
                    SPH::FSI::PressureForceFromFluid, SPH::WithUpdate, Riemann, t_correction>(contact);
                viscosity_.template addGeneralPostInteraction<
                    SPH::FSI::ViscousForceFromFluid, SPH::WithUpdate, SPH::Viscosity, t_correction>(contact);
                wall.bindForceFields();
            }

            void updateViscosity()
            {
                if constexpr (k_linear)
                {
                    correctionMatrix_.exec();
                }
                viscosity_.exec();
            }

            void advanceAcoustic(Real timeStep)
            {
                firstAcousticHalf_.exec(timeStep);
                secondAcousticHalf_.exec(timeStep);
            }

        private:
            static CorrectionMatrix makeCorrectionMatrix(SPH::Inner<>& inner)
            {
                if constexpr (k_linear)
                {
                    return CorrectionMatrix(inner, k_linearCorrectionThreshold);
                }
                else
                {
                    return {};
                }
            }

            // Register the fluid matrix before constructing the operators that read it.
            CorrectionMatrix correctionMatrix_;
            SPH::InteractionDynamicsCK<CpuExecutionPolicy, SPH::fluid_dynamics::
                AcousticStep1stHalf<SPH::Inner<SPH::OneLevel, Riemann, t_correction>>> firstAcousticHalf_;
            SPH::InteractionDynamicsCK<CpuExecutionPolicy, SPH::fluid_dynamics::
                AcousticStep2ndHalf<SPH::Inner<SPH::OneLevel, Riemann, t_correction>>> secondAcousticHalf_;
            SPH::InteractionDynamicsCK<CpuExecutionPolicy, SPH::fluid_dynamics::
                ViscousForceCK<SPH::Inner<SPH::WithUpdate, SPH::Viscosity, t_correction>>> viscosity_;
        };

        struct FluidDynamics
        {
            using UncorrectedInteractions = FluidInteractions<SPH::NoKernelCorrectionCK>;
            using CorrectedInteractions = FluidInteractions<SPH::LinearCorrectionCK>;
            using Interactions = std::variant<UncorrectedInteractions, CorrectedInteractions>;

            FluidDynamics(SPH::FluidBody& body, const Vec3& gravity, Real referenceVelocity,
                          KernelCorrection kernelCorrection)
                : inner(body), cellList(body), updateInner(inner), sort(body),
                  gravityForce(body, SPH::Gravity(toSphinxsysVector(gravity))), advectionSetup(body),
                  updatePosition(body), interactions(makeInteractions(inner, kernelCorrection)),
                  compressionSummation(inner), regularizeDensity(body),
                  advectionTimeStep(body, referenceVelocity), acousticTimeStep(body)
            {
            }

            void addWall(WallParticleGroup& wall)
            {
                compressionSummation.addPostContactInteraction<>(wall.fluidToWall());
                std::visit([&](auto& operators) { operators.addWall(wall); }, interactions);
            }

            void addWallReaction(WallParticleGroup& wall)
            {
                std::visit([&](auto& operators) { operators.addWallReaction(wall); }, interactions);
            }

            void updateViscosity()
            {
                std::visit([](auto& operators) { operators.updateViscosity(); }, interactions);
            }

            void advanceAcoustic(Real timeStep)
            {
                std::visit([&](auto& operators) { operators.advanceAcoustic(timeStep); }, interactions);
            }

            SPH::Inner<> inner;
            CellList cellList;
            SPH::UpdateRelation<CpuExecutionPolicy, SPH::Inner<>> updateInner;
            SPH::ParticleSortCK<CpuExecutionPolicy> sort;
            SPH::StateDynamics<CpuExecutionPolicy, SPH::GravityForceCK<SPH::Gravity>> gravityForce;
            SPH::StateDynamics<CpuExecutionPolicy, SPH::fluid_dynamics::AdvectionStepSetup> advectionSetup;
            SPH::StateDynamics<CpuExecutionPolicy, SPH::fluid_dynamics::UpdateParticlePosition> updatePosition;

            // The acoustic operators register velocity and compression for the later dynamics.
            Interactions interactions;
            SPH::InteractionDynamicsCK<CpuExecutionPolicy, SPH::fluid_dynamics::CompressionSummation<SPH::Inner<>>>
                compressionSummation;
            SPH::StateDynamics<CpuExecutionPolicy, SPH::fluid_dynamics::
                DensityRegularization<SPH::SPHBody, SPH::WeaklyCompressibleFluid, SPH::FreeSurface>> regularizeDensity;
            SPH::ReduceDynamicsCK<CpuExecutionPolicy, SPH::fluid_dynamics::AdvectionTimeStepCK> advectionTimeStep;
            SPH::ReduceDynamicsCK<
                CpuExecutionPolicy, SPH::fluid_dynamics::AcousticTimeStepCK<SPH::WeaklyCompressibleFluid>>
                acousticTimeStep;

        private:
            static Interactions makeInteractions(SPH::Inner<>& inner, KernelCorrection kernelCorrection)
            {
                switch (kernelCorrection)
                {
                case KernelCorrection::None:
                    return Interactions(std::in_place_type<UncorrectedInteractions>, inner);
                case KernelCorrection::Linear:
                    return Interactions(std::in_place_type<CorrectedInteractions>, inner);
                }
                throw std::invalid_argument("Unknown SPH kernel gradient correction.");
            }
        };
    } // namespace

    struct SPHBackend::Impl
    {
        tbb::task_arena cpuArena;

        Impl(const FluidConfig& config,
             const FluidProperties& properties,
             const std::vector<FluidParticleInput>& fluid,
             const std::vector<WallSample>& walls,
             const std::vector<WallMotion>& initialWallMotions,
             const Vec3& gravity,
             Real timeOrigin,
             int cpuThreadCount)
            : cpuArena(cpuThreadCount > 0 ? cpuThreadCount : tbb::task_arena::automatic),
              bounds_(toSphinxsysVector(config.domainMinimum), toSphinxsysVector(config.domainMaximum)),
              system_(bounds_, properties.spacing),
              fluid_(system_, SPH::makeShared<SPH::GeometricShapeBox>(bounds_, "Fluid")),
              wallSamples_(walls), fixedOwnerTorqueCenters_(initialWallMotions.size())
        {
            cpuArena.execute([&]
            {
                initializeBodies(config, properties, fluid, initialWallMotions, gravity, timeOrigin);
            });
        }

        void initializeBodies(const FluidConfig& config,
                              const FluidProperties& properties,
                              const std::vector<FluidParticleInput>& fluid,
                              const std::vector<WallMotion>& initialWallMotions,
                              const Vec3& gravity,
                              Real timeOrigin)
        {
            // Input validation guarantees positive finite spacing and reference density.
            const Real smoothingRatio = properties.smoothingLength / properties.spacing;
            fluid_.defineAdaptationRatios(smoothingRatio);
            const Real referenceDensity = properties.referenceDensity;
            auto& eos = fluid_.defineMatterMaterial<SPH::WeaklyCompressibleFluid>(
                referenceDensity, properties.soundSpeed);
            fluid_.addMaterialProperty<SPH::Viscosity>(properties.dynamicViscosity);

            std::vector<detail::ParticlePositionAndVolume> points;
            points.reserve(fluid.size());
            for (const auto& particle : fluid)
            {
                const Real volume = particle.mass / referenceDensity;
                points.push_back({toSphinxsysVector(particle.position), volume});
            }
            fluidRows_ = &fluid_.generateParticles<SPH::BaseParticles, detail::ParticlePositionsAndVolumes>(points);
            // This backend has a fixed fluid population and SPHinXsys sorting only permutes its rows.
            if (fluidRows_->TotalRealParticles() != fluid.size())
            {
                throw std::runtime_error("The SPHinXsys backend generated a different fluid particle count.");
            }

            std::vector<std::size_t> fixed;
            std::vector<std::size_t> moving;
            for (std::size_t index = 0; index < wallSamples_.size(); ++index)
            {
                const auto& sample = wallSamples_[index];
                if (sample.moving)
                {
                    moving.push_back(index);
                }
                else
                {
                    fixed.push_back(index);
                    fixedOwnerTorqueCenters_[sample.ownerIndex] = initialWallMotions[sample.ownerIndex].position;
                }
            }
            if (!fixed.empty())
            {
                fixedWall_ = std::make_unique<WallParticleGroup>(
                    system_, fluid_, bounds_, wallSamples_, initialWallMotions,
                    std::move(fixed), false, smoothingRatio);
            }
            if (!moving.empty())
            {
                movingWall_ = std::make_unique<WallParticleGroup>(
                    system_, fluid_, bounds_, wallSamples_, initialWallMotions,
                    std::move(moving), true, smoothingRatio);
            }
            dynamics_ = std::make_unique<FluidDynamics>(
                fluid_, gravity, config.referenceVelocity, config.kernelCorrection);
            for (auto* wall : {fixedWall_.get(), movingWall_.get()})
            {
                if (wall)
                {
                    dynamics_->addWall(*wall);
                }
            }
            for (auto* wall : {fixedWall_.get(), movingWall_.get()})
            {
                if (wall)
                {
                    dynamics_->addWallReaction(*wall);
                }
            }

            originalId_ = fluidRows_->getVariableDataByName<SPH::UnsignedInt>("OriginalID");
            position_ = fluidRows_->getVariableDataByName<SPH::Vecd>("Position");
            velocity_ = fluidRows_->getVariableDataByName<SPH::Vecd>("Velocity");
            density_ = fluidRows_->getVariableDataByName<SPH::Real>("Density");
            pressure_ = fluidRows_->getVariableDataByName<SPH::Real>("Pressure");
            auto* mass = fluidRows_->getVariableDataByName<SPH::Real>("Mass");
            auto* compression = fluidRows_->getVariableDataByName<SPH::Real>("Compression");
            for (std::size_t row = 0; row < fluid.size(); ++row)
            {
                velocity_[row] = toSphinxsysVector(fluid[row].velocity);
                mass[row] = fluid[row].mass;
                density_[row] = fluid[row].density;
                // Input validation guarantees positive finite reference density.
                compression[row] = density_[row] / referenceDensity;
                pressure_[row] = eos.getPressure(density_[row]);
            }

            dynamics_->gravityForce.exec();
            refreshRelations(true);
            published_.wallLoads.reserve(initialWallMotions.size());
            published_.DEMEndpointTime = timeOrigin;
            published_.acceptedTime = timeOrigin;
            published_.positionCommitTime = timeOrigin;
            candidate_.wallLoads.reserve(initialWallMotions.size());
            published_.fluid.resize(fluid.size());
            collectFluidState(published_.fluid);
            candidate_.fluid.resize(fluid.size());
        }

        Real prepareAcousticStep(const std::vector<WallMotion>& walls)
        {
            requireHealthy();
            if (pending_)
            {
                throw std::logic_error("Accept the pending SPHinXsys acoustic step before preparing another.");
            }
            if (walls.size() != fixedOwnerTorqueCenters_.size())
            {
                throw std::invalid_argument("A SPHinXsys step requires one motion per configured wall owner.");
            }
            return prepareStep(walls);
        }

        /// Prepares native dynamics on the CPU arena with all lifecycle and wall-count preconditions established.
        /// @param walls One motion per configured wall owner at the acoustic start.
        /// @return The prepared acoustic step duration [s].
        Real prepareStep(const std::vector<WallMotion>& walls)
        {
            PendingAcousticStep step;
            step.startTime = published_.acceptedTime;
            step.ownerTorqueCenters.reserve(walls.size());
            for (std::size_t index = 0; index < walls.size(); ++index)
            {
                step.ownerTorqueCenters.push_back(fixedOwnerTorqueCenters_[index].value_or(walls[index].position));
            }

            try
            {
                return cpuArena.execute([&]
                {
                    if (movingWall_)
                    {
                        movingWall_->updateWallKinematics<true>(wallSamples_, walls);
                    }
                    if (advectionElapsed_ == 0)
                    {
                        // The first configuration was built with the initial wall states.
                        if (advectionStepIndex_ != 0)
                        {
                            refreshRelations(false);
                        }
                        dynamics_->compressionSummation.exec();
                        dynamics_->regularizeDensity.exec();
                        dynamics_->advectionSetup.exec();
                        advectionDt_ = dynamics_->advectionTimeStep.exec();
                        if (!(advectionDt_ > 0))
                        {
                            throw std::runtime_error("The SPHinXsys advection window must be positive.");
                        }
                        dynamics_->updateViscosity();
                    }

                    step.dt = dynamics_->acousticTimeStep.exec();
                    step.endTime = step.startTime + step.dt;
                    if (!isFinite(step.endTime) || !(step.endTime > step.startTime))
                    {
                        throw std::runtime_error("The SPHinXsys acoustic step cannot advance the fluid clock.");
                    }
                    pending_ = std::move(step);
                    return pending_->dt;
                });
            }
            catch (...)
            {
                failed_ = true;
                throw;
            }
        }

        void advancePreparedStep(Real DEMEndpointTime)
        {
            requireHealthy();
            if (!pending_)
            {
                throw std::logic_error("Prepare a SPHinXsys acoustic step before advancing it.");
            }
            if (!isFinite(DEMEndpointTime) || DEMEndpointTime < published_.DEMEndpointTime ||
                !advancePreparedStepIfReady(DEMEndpointTime))
            {
                throw std::invalid_argument("The pending SPHinXsys step does not fit the current DEM endpoint.");
            }
        }

        /// Advances the ready step on the native CPU arena after testing only its stored endpoint.
        /// @param DEMEndpointTime Validated DEM endpoint for the pending step [s].
        /// @return The new accepted SPH time [s], or no value if the step is left pending.
        std::optional<Real> advancePreparedStepIfReady(Real DEMEndpointTime)
        {
            const auto& step = *pending_;
            const Real endTime = step.endTime;
            if (endTime > DEMEndpointTime)
            {
                return std::nullopt;
            }

            try
            {
                return cpuArena.execute([&]
                {
                    dynamics_->advanceAcoustic(step.dt);
                    collectWallLoads(candidate_.wallLoads, step);
                    auto& nativeTime = system_.svPhysicalTime();
                    nativeTime.setValue(nativeTime.getValue() + step.dt);
                    advectionElapsed_ += step.dt;
                    candidate_.DEMEndpointTime = DEMEndpointTime;
                    candidate_.acceptedTime = endTime;
                    candidate_.positionCommitTime = published_.positionCommitTime;
                    const bool positionCommitted = advectionElapsed_ >= advectionDt_;
                    if (positionCommitted)
                    {
                        dynamics_->updatePosition.exec();
                        candidate_.positionCommitTime = endTime;
                        ++advectionStepIndex_;
                        advectionElapsed_ = 0;
                    }

                    // SPHinXsys sorting leaves transient pressure and density columns in their pre-sort order.
                    collectFluidState(candidate_.fluid);
                    if (positionCommitted && advectionStepIndex_ % k_sortInterval == 0)
                    {
                        dynamics_->sort.exec();
                    }
                    std::swap(published_, candidate_);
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

        std::optional<Real> preparedAcousticTimeStep() const noexcept
        {
            if (!failed_ && pending_)
            {
                return pending_->dt;
            }
            return std::nullopt;
        }

        Real acceptedTime() const noexcept { return published_.acceptedTime; }

        const std::vector<WallLoad>& wallLoads() const noexcept { return published_.wallLoads; }

        const SPHCouplingResult& result() const noexcept { return published_; }

    private:
        struct PendingAcousticStep
        {
            Real startTime{};
            Real endTime{}; ///< Validated finite acoustic endpoint [s].
            Real dt{};
            std::vector<Vec3> ownerTorqueCenters;
        };

        void requireHealthy() const
        {
            if (failed_)
            {
                throw std::logic_error("The SPHinXsys backend failed during a native step and cannot resume.");
            }
        }

        void refreshRelations(bool first)
        {
            dynamics_->cellList.exec();
            if (first && fixedWall_)
            {
                fixedWall_->refreshCellList();
            }
            if (movingWall_)
            {
                movingWall_->refreshCellList();
            }
            dynamics_->updateInner.exec();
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
            // The native generator assigns consecutive IDs and sorting only permutes them.
            SPH::particle_for(CpuExecutionPolicy{}, SPH::IndexRange(0, rows.size()), [&](std::size_t row)
            {
                const auto id = static_cast<std::size_t>(originalId_[row]);
                rows[id] = {id, fromSphinxsysVector(position_[row]), fromSphinxsysVector(velocity_[row]),
                            density_[row], pressure_[row]};
            });
        }

        void collectWallLoads(std::vector<WallLoad>& loads, const PendingAcousticStep& step) const
        {
            loads.resize(step.ownerTorqueCenters.size());
            for (std::size_t owner = 0; owner < loads.size(); ++owner)
            {
                loads[owner] = {{}, {}, step.ownerTorqueCenters[owner], step.endTime, step.startTime};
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
        std::vector<WallSample> wallSamples_;
        std::vector<std::optional<Vec3>> fixedOwnerTorqueCenters_;
        std::unique_ptr<WallParticleGroup> fixedWall_;
        std::unique_ptr<WallParticleGroup> movingWall_;
        std::unique_ptr<FluidDynamics> dynamics_;
        SPH::BaseParticles* fluidRows_{};
        const SPH::UnsignedInt* originalId_{};
        const SPH::Vecd* position_{};
        SPH::Vecd* velocity_{};
        SPH::Real* density_{};
        SPH::Real* pressure_{};
        SPHCouplingResult published_;
        SPHCouplingResult candidate_;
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
                                int cpuThreadCount)
    {
        if (impl_)
        {
            throw std::logic_error("The SPHinXsys backend has already been initialized.");
        }
        if (cpuThreadCount < 0)
        {
            throw std::invalid_argument("The SPHinXsys CPU thread count must be nonnegative.");
        }
        const auto properties = validateInputs(config, fluid, walls, initialWallMotions, gravity, timeOrigin);
        const std::scoped_lock lock(nativeInitialization);
        initializeSphinxsysIO();
        impl_ = std::make_unique<Impl>(config, properties, fluid, walls, initialWallMotions, gravity, timeOrigin,
                                      cpuThreadCount);
    }

    bool SPHBackend::isInitialized() const noexcept { return static_cast<bool>(impl_); }

    Real SPHBackend::prepareAcousticStep(const std::vector<WallMotion>& walls)
    {
        if (!impl_)
        {
            throw std::logic_error("Initialize the SPHinXsys backend before preparing a step.");
        }
        return impl_->prepareAcousticStep(walls);
    }

    void SPHBackend::prepareAcousticStepForCoupling(const std::vector<WallMotion>& walls)
    {
        impl_->prepareStep(walls);
    }

    std::optional<Real> SPHBackend::preparedAcousticTimeStep() const noexcept
    {
        return impl_ ? impl_->preparedAcousticTimeStep() : std::nullopt;
    }

    void SPHBackend::advancePreparedStep(Real DEMEndpointTime)
    {
        if (!impl_)
        {
            throw std::logic_error("Initialize the SPHinXsys backend before advancing a step.");
        }
        impl_->advancePreparedStep(DEMEndpointTime);
    }

    std::optional<Real> SPHBackend::advancePreparedStepIfReady(Real DEMEndpointTime)
    {
        return impl_->advancePreparedStepIfReady(DEMEndpointTime);
    }

    Real SPHBackend::acceptedTime() const
    {
        if (!impl_)
        {
            throw std::logic_error("Initialize the SPHinXsys backend before reading its accepted time.");
        }
        return impl_->acceptedTime();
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
} // namespace fundem
