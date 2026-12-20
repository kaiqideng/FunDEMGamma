/// @file SPHBackend.cpp
#include "sph/SPHBackend.h"

#include "sph/SPHSurfaceTension.h"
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
        SPH::Vecd position_;
        SPH::Real volume_;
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
                          const std::vector<fundem::detail::ParticlePositionAndVolume>& points,
                          UnsignedInt reserve = 0)
            : ParticleGenerator<BaseParticles>(body, particles), points_(points), reserve_(reserve)
        {
        }

    private:
        void prepareGeometricData() override
        {
            for (const auto& point : points_)
            {
                addPositionAndVolumetricMeasure(point.position_, point.volume_);
            }
        }

        /// Reserve all finite jet rows before the native operators bind their field pointers.
        void setAllParticleBounds() override
        {
            ParticleGenerator<BaseParticles>::setAllParticleBounds();
            base_particles_.increaseParticlesBounds(reserve_);
        }

        const std::vector<fundem::detail::ParticlePositionAndVolume>& points_;
        UnsignedInt reserve_;
    };
} // namespace SPH

namespace fundem
{
    namespace
    {
        using CpuExecutionPolicy = SPH::execution::ParallelPolicy;
        static_assert(std::is_same_v<SPH::Real, double>, "The CPU SPHinXsys backend requires double precision.");
        using Riemann = SPH::AcousticRiemannSolverCK;
        using SPHCellLinkedListUpdate = SPH::UpdateCellLinkedList<CpuExecutionPolicy, SPH::RealBody>;
        using ContactUpdate = SPH::UpdateRelation<CpuExecutionPolicy, SPH::Contact<>>;

        constexpr std::size_t k_sortInterval{100};
        constexpr Real k_unitTolerance{1e-8};
        constexpr Real k_advectionCfl{0.25}; ///< Same displacement scale as the native advection step.
        // Matches the pinned SPHinXsys 3D dam break's blend toward identity for weak kernel support.
        constexpr Real k_linearCorrectionThreshold{0.5};

        std::mutex nativeInitialization; ///< Serializes native process-wide setup and system construction.

        SPH::Vecd toSphinxsysVector(const Vec3& value) { return {value.x, value.y, value.z}; }
        Vec3 fromSphinxsysVector(const SPH::Vecd& value) { return {value[0], value[1], value[2]}; }

        SPH::Vecd toNativeCheckpointValue(const Vec3& value) { return toSphinxsysVector(value); }
        Vec3 fromNativeCheckpointValue(const SPH::Vecd& value) { return fromSphinxsysVector(value); }
        SPH::Real toNativeCheckpointValue(Real value) { return value; }
        Real fromNativeCheckpointValue(SPH::Real value) { return value; }
        SPH::UnsignedInt toNativeCheckpointValue(std::size_t value) { return static_cast<SPH::UnsignedInt>(value); }
        std::size_t fromNativeCheckpointValue(SPH::UnsignedInt value) { return value; }

        SPH::Matd toNativeCheckpointValue(const Mat3& value)
        {
            SPH::Matd result;
            for (int row = 0; row < 3; ++row)
            {
                for (int column = 0; column < 3; ++column)
                {
                    result(row, column) = value(row, column);
                }
            }
            return result;
        }

        Mat3 fromNativeCheckpointValue(const SPH::Matd& value)
        {
            return {value(0, 0), value(0, 1), value(0, 2), value(1, 0), value(1, 1), value(1, 2),
                    value(2, 0), value(2, 1), value(2, 2)};
        }

        /// Captures one typed native particle field in its existing row order.
        template <class t_row, class t_value>
        void captureCheckpointColumn(std::vector<t_row>& rows, SPH::BaseParticles& particles,
                                     const char* name, t_value t_row::* member)
        {
            using NativeValue = decltype(toNativeCheckpointValue(std::declval<t_value>()));
            const auto* source = particles.getVariableDataByName<NativeValue>(name);
            for (std::size_t row = 0; row < rows.size(); ++row)
            {
                rows[row].*member = fromNativeCheckpointValue(source[row]);
            }
        }

        /// Restores one typed field without sorting or running native operators.
        template <class t_row, class t_value>
        void restoreCheckpointColumn(SPH::BaseParticles& particles, const std::vector<t_row>& rows,
                                     const char* name, t_value t_row::* member, std::size_t firstRow = 0)
        {
            using NativeValue = decltype(toNativeCheckpointValue(std::declval<t_value>()));
            auto* destination = particles.getVariableDataByName<NativeValue>(name);
            for (std::size_t row = 0; row < rows.size(); ++row)
            {
                destination[firstRow + row] = toNativeCheckpointValue(rows[row].*member);
            }
        }

        template <class t_visit>
        void visitFluidCheckpointColumns(t_visit visit, KernelCorrection correction, bool hasSurfaceTension)
        {
            using Row = SPHFastStartFluidRow;
            visit("OriginalID", &Row::originalId_);
            visit("Position", &Row::position_);
            visit("Velocity", &Row::velocity_);
            visit("Displacement", &Row::displacement_);
            visit("Force", &Row::force_);
            visit("ForcePrior", &Row::forcePrior_);
            visit("GravityForceCK", &Row::gravityForce_);
            visit("PreviousGravityForceCK", &Row::previousGravityForce_);
            visit("ViscousForce", &Row::viscousForce_);
            visit("PreviousViscousForce", &Row::previousViscousForce_);
            if (hasSurfaceTension)
            {
                visit("PreviousSurfaceTensionForce", &Row::previousSurfaceTensionForce_);
            }
            visit("Mass", &Row::mass_);
            visit("Density", &Row::density_);
            visit("Pressure", &Row::pressure_);
            visit("VolumetricMeasure", &Row::volume_);
            visit("VolumetricMeasureRef", &Row::referenceVolume_);
            visit("Compression", &Row::compression_);
            visit("CompressionRate", &Row::compressionRate_);
            if (correction == KernelCorrection::Linear)
            {
                visit("LinearCorrectionMatrix", &Row::linearCorrectionMatrix_);
            }
        }

        template <class t_visit>
        void visitWallCheckpointColumns(t_visit visit)
        {
            using Row = SPHFastStartWallRow;
            visit("Position", &Row::position_);
            visit("NormalDirection", &Row::normal_);
            visit("Velocity", &Row::velocity_);
            visit("Acceleration", &Row::acceleration_);
            visit("Force", &Row::force_);
            visit("ForcePrior", &Row::forcePrior_);
            visit("PressureForceFromFluid", &Row::pressureForce_);
            visit("PreviousPressureForceFromFluid", &Row::previousPressureForce_);
            visit("ViscousForceFromFluid", &Row::viscousForce_);
            visit("PreviousViscousForceFromFluid", &Row::previousViscousForce_);
        }

        /// Captures the active portion of the native relation's ordered compressed rows.
        template <class t_relation>
        void captureCheckpointRelation(SPHFastStartRelation& saved, t_relation& relation,
                                       std::size_t sourceCount, bool current)
        {
            // At a closed jet window the previous offsets can be shorter than the new population.
            if (!current)
            {
                saved.offsets_.assign(sourceCount + 1, 0);
                return;
            }
            const auto* offsets = relation.dvParticleOffset()->Data();
            const auto* neighbors = relation.dvNeighborIndex()->Data();
            saved.offsets_.assign(offsets, offsets + sourceCount + 1);
            saved.neighbors_.assign(neighbors, neighbors + saved.offsets_.back());
        }

        /// Restores validated compressed rows and refreshes native views if the indices reallocate.
        template <class t_relation>
        void restoreCheckpointRelation(t_relation& relation, const SPHFastStartRelation& saved)
        {
            auto* indices = relation.dvNeighborIndex();
            if (saved.neighbors_.size() > indices->getSize())
            {
                indices->reallocateData(CpuExecutionPolicy{}, static_cast<SPH::UnsignedInt>(saved.neighbors_.size()));
                relation.resetComputingKernelUpdated();
            }
            std::copy(saved.offsets_.begin(), saved.offsets_.end(), relation.dvParticleOffset()->Data());
            std::copy(saved.neighbors_.begin(), saved.neighbors_.end(), indices->Data());
        }

        bool isPositiveFinite(Real value) noexcept
        {
            return value > 0 && isFinite(value);
        }

        bool isInsideDomain(const Vec3& position, const FluidConfig& config) noexcept
        {
            const auto& lower = config.domainMinimum_;
            const auto& upper = config.domainMaximum_;
            return position.x >= lower.x && position.x <= upper.x &&
                   position.y >= lower.y && position.y <= upper.y &&
                   position.z >= lower.z && position.z <= upper.z;
        }

        void validateWallMotions(const std::vector<WallMotion>& motions)
        {
            for (const auto& motion : motions)
            {
                const Real orientationNorm = normSquared(motion.orientation_);
                if (!isFinite(motion.position_) || !isFinite(orientationNorm) ||
                    std::abs(orientationNorm - 1) > k_unitTolerance || !isFinite(motion.linearVelocity_) ||
                    !isFinite(motion.angularVelocity_) || !isFinite(motion.linearAcceleration_) ||
                    !isFinite(motion.angularAcceleration_))
                {
                    throw std::invalid_argument("Invalid world kinematics for a SPHinXsys wall owner.");
                }
            }
        }

        void requireMatchingProperties(const FluidProperties& actual, const FluidProperties& expected,
                                       std::size_t particleIndex)
        {
            const std::array<std::pair<Real FluidProperties::*, const char*>, 6> fields{{
                {&FluidProperties::spacing_, "spacing"},
                {&FluidProperties::smoothingLength_, "smoothing length"},
                {&FluidProperties::referenceDensity_, "reference density"},
                {&FluidProperties::soundSpeed_, "sound speed"},
                {&FluidProperties::dynamicViscosity_, "dynamic viscosity"},
                {&FluidProperties::surfaceTension_, "surface tension"},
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
                                       Real timeOrigin,
                                       bool restoring = false, bool hasJets = false)
        {
            const Vec3 extent = config.domainMaximum_ - config.domainMinimum_;
            if (!isFinite(config.domainMinimum_) || !isFinite(config.domainMaximum_) || !isFinite(extent) ||
                extent.x <= 0 || extent.y <= 0 || extent.z <= 0 || !isFinite(gravity) ||
                !isFinite(config.referenceVelocity_) || config.referenceVelocity_ < 0 || !isFinite(timeOrigin))
            {
                throw std::invalid_argument("SPHinXsys requires finite domain bounds, gravity, and time settings.");
            }
            if ((fluid.empty() && !hasJets) || fluid.size() > std::numeric_limits<SPH::UnsignedInt>::max() ||
                walls.size() > std::numeric_limits<SPH::UnsignedInt>::max())
            {
                throw std::invalid_argument("SPHinXsys requires a representable, nonempty fluid population.");
            }

            const FluidProperties properties = fluid.empty() ? config.defaultProperties_ :
                fluid.front().properties_.value_or(config.defaultProperties_);
            if (!isPositiveFinite(properties.spacing_) || !isPositiveFinite(properties.smoothingLength_) ||
                !isPositiveFinite(properties.referenceDensity_) || !isPositiveFinite(properties.soundSpeed_) ||
                !isFinite(properties.dynamicViscosity_) || properties.dynamicViscosity_ < 0 ||
                !isFinite(properties.surfaceTension_) || properties.surfaceTension_ < 0 ||
                !isFinite(config.defaultProperties_.surfaceTension_) || config.defaultProperties_.surfaceTension_ < 0)
            {
                throw std::invalid_argument("Invalid material or adaptation parameters for the SPHinXsys fluid body.");
            }
            // The reference spacing was validated positive above.
            const Real smoothingRatio = properties.smoothingLength_ / properties.spacing_;
            if (!isPositiveFinite(smoothingRatio))
            {
                throw std::invalid_argument("The SPHinXsys smoothing length to spacing ratio is unrepresentable.");
            }
            for (std::size_t index = 0; index < fluid.size(); ++index)
            {
                const auto& particle = fluid[index];
                requireMatchingProperties(particle.properties_.value_or(config.defaultProperties_), properties, index);
                const bool validPosition =
                    restoring ? isFinite(particle.position_) : isInsideDomain(particle.position_, config);
                if (!validPosition || !isFinite(particle.velocity_) ||
                    !isPositiveFinite(particle.mass_) || !isPositiveFinite(particle.density_))
                {
                    throw std::invalid_argument("Invalid initial state for SPH particle " + std::to_string(index) + '.');
                }
                // Both density denominators have been validated strictly positive and finite.
                if (!isPositiveFinite(particle.mass_ / properties.referenceDensity_) ||
                    !isPositiveFinite(particle.mass_ / particle.density_))
                {
                    throw std::invalid_argument("SPH particle " + std::to_string(index) + " has unrepresentable volume.");
                }
            }

            validateWallMotions(initialWallMotions);
            std::vector<std::optional<bool>> movingOwners(initialWallMotions.size());
            for (const auto& sample : walls)
            {
                const Real normalNorm = normSquared(sample.localNormal_);
                if (sample.ownerIndex_ >= initialWallMotions.size() || !isFinite(sample.localPosition_) ||
                    !isFinite(normalNorm) || std::abs(normalNorm - 1) > k_unitTolerance ||
                    !isPositiveFinite(sample.volume_))
                {
                    throw std::invalid_argument("Invalid local SPHinXsys wall sample or owner index.");
                }
                auto& moving = movingOwners[sample.ownerIndex_];
                if (moving && *moving != sample.moving_)
                {
                    throw std::invalid_argument("SPHinXsys samples of a single owner must use the same motion mode.");
                }
                moving = sample.moving_;

                Vec3 position, normal, velocity, acceleration;
                transformWallSample(
                    position, normal, velocity, acceleration, sample, initialWallMotions[sample.ownerIndex_]);
                if (!isInsideDomain(position, config) || !isFinite(normal) ||
                    !isFinite(velocity) || !isFinite(acceleration))
                {
                    throw std::invalid_argument("Invalid initial world kinematics for a SPHinXsys wall sample.");
                }
            }
            return properties;
        }

        std::vector<FluidParticleInput> makeCheckpointFluidInputs(const SPHBackendFastStartData& data)
        {
            std::vector<FluidParticleInput> fluid;
            fluid.reserve(data.fluid_.size());
            for (const auto& row : data.fluid_)
            {
                fluid.push_back({row.position_, row.velocity_, row.mass_, row.density_, data.properties_});
            }
            return fluid;
        }

        void validateCheckpointRelation(const SPHFastStartRelation& relation,
                                        std::size_t sourceCount, std::size_t targetCount)
        {
            if (relation.offsets_.size() != sourceCount + 1 || relation.offsets_.front() != 0 ||
                relation.offsets_.back() != relation.neighbors_.size() ||
                relation.neighbors_.size() > std::numeric_limits<SPH::UnsignedInt>::max() ||
                !std::is_sorted(relation.offsets_.begin(), relation.offsets_.end()) ||
                std::any_of(relation.neighbors_.begin(), relation.neighbors_.end(),
                            [targetCount](std::size_t index) { return index >= targetCount; }))
            {
                throw std::invalid_argument("Invalid native SPH checkpoint relation.");
            }
        }

        void validateCheckpointWallGroup(const SPHFastStartWallGroup& group,
                                         std::size_t wallCount, std::size_t fluidCount)
        {
            if (group.rows_.size() != wallCount)
            {
                throw std::invalid_argument("The native SPH checkpoint wall group has the wrong particle count.");
            }
            if (wallCount == 0)
            {
                if (!group.fluidToWall_.offsets_.empty() || !group.fluidToWall_.neighbors_.empty() ||
                    !group.wallToFluid_.offsets_.empty() || !group.wallToFluid_.neighbors_.empty())
                {
                    throw std::invalid_argument("An absent native SPH wall group has checkpoint relations.");
                }
                return;
            }
            validateCheckpointRelation(group.fluidToWall_, fluidCount, wallCount);
            validateCheckpointRelation(group.wallToFluid_, wallCount, fluidCount);
            for (const auto& row : group.rows_)
            {
                const Real normalNorm = normSquared(row.normal_);
                if (!isFinite(row.position_) || !isFinite(normalNorm) || std::abs(normalNorm - 1) > k_unitTolerance ||
                    !isFinite(row.velocity_) || !isFinite(row.acceleration_) || !isFinite(row.force_) ||
                    !isFinite(row.forcePrior_) || !isFinite(row.pressureForce_) ||
                    !isFinite(row.previousPressureForce_) || !isFinite(row.viscousForce_) ||
                    !isFinite(row.previousViscousForce_))
                {
                    throw std::invalid_argument("Invalid native SPH checkpoint wall particle state.");
                }
            }
        }

        void validateNativeCheckpoint(const SPHBackendFastStartData& data, const std::vector<FluidParticleInput>& fluid)
        {
            const auto& published = data.published_;
            validateInputs(data.config_, fluid, data.wallSamples_, data.initialWallMotions_, data.gravity_,
                           published.acceptedTime_, true, !data.jets_.empty());
            if (fluid.empty())
            {
                // An idle inlet has no active row against which to validate the saved material.
                requireMatchingProperties(data.properties_, data.config_.defaultProperties_, 0);
            }
            const auto correction = data.config_.kernelCorrection_;
            if (correction != KernelCorrection::None && correction != KernelCorrection::Linear)
            {
                throw std::invalid_argument("Unknown SPH checkpoint kernel gradient correction.");
            }
            if (fluid.size() >= std::numeric_limits<SPH::UnsignedInt>::max() ||
                data.wallSamples_.size() >= std::numeric_limits<SPH::UnsignedInt>::max() ||
                published.fluid_.size() != fluid.size() || published.jetCount_ != data.jets_.size() ||
                (fluid.empty() && data.advectionElapsed_ != 0))
            {
                throw std::invalid_argument("Invalid native SPH checkpoint population or publication size.");
            }
            if (!isFinite(data.nativeTime_) || data.nativeTime_ < 0 || !isFinite(published.DEMEndpointTime_) ||
                !isFinite(published.positionCommitTime_) || published.positionCommitTime_ > published.acceptedTime_ ||
                published.acceptedTime_ > published.DEMEndpointTime_ || !isFinite(data.advectionElapsed_) ||
                data.advectionElapsed_ < 0 || !(data.advectionTimeStep_ >= 0) ||
                (data.advectionElapsed_ > 0 && data.advectionElapsed_ >= data.advectionTimeStep_))
            {
                throw std::invalid_argument("Invalid native SPH checkpoint clocks or advection window.");
            }

            const std::size_t ownerCount = data.initialWallMotions_.size();
            if (data.pending_)
            {
                const auto& step = *data.pending_;
                if (step.startTime_ != published.acceptedTime_ || !isPositiveFinite(step.dt_) ||
                    !isFinite(step.endTime_) || step.endTime_ <= step.startTime_ ||
                    step.endTime_ != step.startTime_ + step.dt_ || !(data.advectionTimeStep_ > 0) ||
                    step.ownerTorqueCenters_.size() != ownerCount ||
                    std::any_of(step.ownerTorqueCenters_.begin(),
                                step.ownerTorqueCenters_.end(),
                                [](const Vec3& center)
                                {
                                    return !isFinite(center);
                                }))
                {
                    throw std::invalid_argument("Invalid pending acoustic step in the native SPH checkpoint.");
                }
            }

            std::vector<bool> seen(fluid.size());
            for (std::size_t index = 0; index < fluid.size(); ++index)
            {
                const auto& row = data.fluid_[index];
                const auto& visible = published.fluid_[index];
                if (visible.jetIndex_ < -1 || (visible.jetIndex_ == -1 && visible.isJetInlet_) ||
                    (visible.jetIndex_ >= 0 && static_cast<std::size_t>(visible.jetIndex_) >= data.jets_.size()) ||
                    row.originalId_ >= fluid.size() || seen[row.originalId_] || visible.originalId_ != index ||
                    !isFinite(row.displacement_) || !isFinite(row.force_) || !isFinite(row.forcePrior_) ||
                    !isFinite(row.gravityForce_) || !isFinite(row.previousGravityForce_) ||
                    !isFinite(row.viscousForce_) || !isFinite(row.previousViscousForce_) ||
                    !isFinite(row.previousSurfaceTensionForce_) ||
                    (data.properties_.surfaceTension_ == 0 && row.previousSurfaceTensionForce_ != Vec3{}) ||
                    !isFinite(row.pressure_) || !isPositiveFinite(row.volume_) ||
                    !isPositiveFinite(row.referenceVolume_) || !isPositiveFinite(row.compression_) ||
                    !isFinite(row.compressionRate_) || !isFinite(row.linearCorrectionMatrix_) ||
                    !isFinite(visible.position_) || !isFinite(visible.velocity_) ||
                    !isPositiveFinite(visible.density_) || !isFinite(visible.pressure_))
                {
                    throw std::invalid_argument("Invalid native SPH checkpoint fluid particle state or identity.");
                }
                seen[row.originalId_] = true;
            }
            if (!published.wallLoads_.empty() && published.wallLoads_.size() != ownerCount)
            {
                throw std::invalid_argument("The native SPH checkpoint has the wrong number of accepted wall loads.");
            }
            for (const auto& load : published.wallLoads_)
            {
                if (!isFinite(load.force_) || !isFinite(load.torque_) || !isFinite(load.torqueCenter_) ||
                    load.sampleTime_ != published.acceptedTime_ || !isFinite(load.wallMotionTime_) ||
                    load.wallMotionTime_ >= load.sampleTime_)
                {
                    throw std::invalid_argument("Invalid accepted wall load in the native SPH checkpoint.");
                }
            }

            const auto movingCount = static_cast<std::size_t>(std::count_if(data.wallSamples_.begin(),
                                                                            data.wallSamples_.end(),
                                                                            [](const WallSample& sample)
                                                                            {
                                                                                return sample.moving_;
                                                                            }));
            validateCheckpointRelation(data.innerRelation_, fluid.size(), fluid.size());
            validateCheckpointWallGroup(data.fixedWall_, data.wallSamples_.size() - movingCount, fluid.size());
            validateCheckpointWallGroup(data.movingWall_, movingCount, fluid.size());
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
                    const auto& motion = motions[sample.ownerIndex_];
                    const Vec3 position = motion.position_ + rotateUnit(motion.orientation_, sample.localPosition_);
                    points.push_back({toSphinxsysVector(position), sample.volume_});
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
                wallCellListUpdate_ = std::make_unique<SPHCellLinkedListUpdate>(body_);
                updateFluidToWall_ = std::make_unique<ContactUpdate>(*fluidToWall_);
                updateWallToFluid_ = std::make_unique<ContactUpdate>(*wallToFluid_);
            }

            SPH::Contact<>& fluidToWall() { return *fluidToWall_; }
            /// Native wall positions and volumes used for liquid support.
            SPH::BaseParticles& particles() { return *particles_; }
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
            /// @param updateGeometry Refresh positions and normals only with the corresponding neighbor lists.
            template <bool t_moving>
            void updateWallKinematics(const std::vector<WallSample>& samples, const std::vector<WallMotion>& motions,
                                      bool updateGeometry = true)
            {
                SPH::particle_for(CpuExecutionPolicy{}, SPH::IndexRange(0, sampleIndices_.size()), [&](std::size_t row)
                {
                    const auto& sample = samples[sampleIndices_[row]];
                    Vec3 position, normal, velocity, acceleration;
                    transformWallSample(position, normal, velocity, acceleration, sample, motions[sample.ownerIndex_]);
                    if (updateGeometry)
                    {
                        position_[row] = toSphinxsysVector(position);
                        normal_[row] = toSphinxsysVector(normal);
                    }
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
            void refreshWallCellList()
            {
                wallCellListUpdate_->exec();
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
                    auto& load = loads[samples[sampleIndices_[row]].ownerIndex_];
                    const SPH::Vecd force = force_[row] + forcePrior_[row];
                    const SPH::Vecd arm = position_[row] - toSphinxsysVector(load.torqueCenter_);
                    load.force_ += fromSphinxsysVector(force);
                    load.torque_ += fromSphinxsysVector(arm.cross(force));
                }
            }

            void captureFastStart(SPHFastStartWallGroup& group, std::size_t fluidCount, bool current) const
            {
                const std::size_t wallCount = sampleIndices_.size();
                group.rows_.resize(wallCount);
                visitWallCheckpointColumns([&](const char* name, auto member)
                {
                    captureCheckpointColumn(group.rows_, *particles_, name, member);
                });
                captureCheckpointRelation(group.fluidToWall_, *fluidToWall_, fluidCount, current);
                captureCheckpointRelation(group.wallToFluid_, *wallToFluid_, wallCount, current);
            }

            void restoreFastStart(const SPHFastStartWallGroup& group)
            {
                visitWallCheckpointColumns([&](const char* name, auto member)
                {
                    restoreCheckpointColumn(*particles_, group.rows_, name, member);
                });
                restoreCheckpointRelation(*fluidToWall_, group.fluidToWall_);
                restoreCheckpointRelation(*wallToFluid_, group.wallToFluid_);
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
            std::unique_ptr<SPHCellLinkedListUpdate> wallCellListUpdate_;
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

            /// Advance momentum before imposing the inlet velocity for the second half.
            void advanceMomentum(Real timeStep) { firstAcousticHalf_.exec(timeStep); }

            /// Advance density and the second half of the particle displacement.
            void advanceDensity(Real timeStep) { secondAcousticHalf_.exec(timeStep); }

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
                : inner_(body), fluidCellListUpdate_(body), updateInner_(inner_), sort_(body),
                  gravityForce_(body, SPH::Gravity(toSphinxsysVector(gravity))), advectionSetup_(body),
                  updatePosition_(body), interactions_(makeInteractions(inner_, kernelCorrection)),
                  compressionSummation_(inner_), regularizeDensity_(body),
                  advectionTimeStep_(body, referenceVelocity), acousticTimeStep_(body)
            {
            }

            void addWall(WallParticleGroup& wall)
            {
                compressionSummation_.addPostContactInteraction<>(wall.fluidToWall());
                std::visit([&](auto& operators) { operators.addWall(wall); }, interactions_);
            }

            void addWallReaction(WallParticleGroup& wall)
            {
                std::visit([&](auto& operators) { operators.addWallReaction(wall); }, interactions_);
            }

            void updateViscosity()
            {
                std::visit([](auto& operators) { operators.updateViscosity(); }, interactions_);
            }

            SPH::Inner<> inner_;
            SPHCellLinkedListUpdate fluidCellListUpdate_;
            SPH::UpdateRelation<CpuExecutionPolicy, SPH::Inner<>> updateInner_;
            SPH::ParticleSortCK<CpuExecutionPolicy> sort_;
            SPH::StateDynamics<CpuExecutionPolicy, SPH::GravityForceCK<SPH::Gravity>> gravityForce_;
            SPH::StateDynamics<CpuExecutionPolicy, SPH::fluid_dynamics::AdvectionStepSetup> advectionSetup_;
            SPH::StateDynamics<CpuExecutionPolicy, SPH::fluid_dynamics::UpdateParticlePosition> updatePosition_;

            // The acoustic operators register velocity and compression for the later dynamics.
            Interactions interactions_;
            SPH::InteractionDynamicsCK<CpuExecutionPolicy, SPH::fluid_dynamics::CompressionSummation<SPH::Inner<>>>
                compressionSummation_;
            SPH::StateDynamics<CpuExecutionPolicy, SPH::fluid_dynamics::
                DensityRegularization<SPH::SPHBody, SPH::WeaklyCompressibleFluid, SPH::FreeSurface>> regularizeDensity_;
            SPH::ReduceDynamicsCK<CpuExecutionPolicy, SPH::fluid_dynamics::AdvectionTimeStepCK> advectionTimeStep_;
            SPH::ReduceDynamicsCK<
                CpuExecutionPolicy, SPH::fluid_dynamics::AcousticTimeStepCK<SPH::WeaklyCompressibleFluid>>
                acousticTimeStep_;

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
        /// Discrete circular section and stable particle-ID ranges of one finite inlet.
        class JetInlet
        {
        public:
            using RangeIdentifier = SPH::SPHBody;
            using VelocityCondition = SPH::fluid_dynamics::EmitterInflowConditionCK<JetInlet, SPH::ConstantInflowSpeed>;

            FluidJet source_;
            Vec3 velocity_;
            std::vector<Vec3> section_;
            std::vector<std::size_t> layerStarts_; ///< First original ID of each created layer.
            std::size_t layerCount_{};
            std::size_t bufferLayers_{};
            std::size_t releasedLayers_{};
            Real layerPeriod_{};

            /// The CK inlet reads its reference frame here. Only the scheduled rows belong to this jet.
            SPH::SingleVariable<SPH::OrientedBox>* svOrientedBox() { return nozzle_.get(); }
            /// Supplies the native fluid body to the CK velocity condition.
            SPH::SPHBody& getSPHBody() { return *fluid_; }
            /// Supplies the uninterrupted fluid clock, including after a restart.
            SPH::SPHSystem& getSPHSystem() { return fluid_->getSPHSystem(); }

            /// Bind after the acoustic operators have registered the velocity field and reserved all rows.
            void bindVelocityCondition(SPH::FluidBody& fluid, Real spacing)
            {
                fluid_ = &fluid;
                // Use a signed speed along the nearest coordinate axis. Axis-aligned jets need no rotation.
                const SPH::Vecd direction = toSphinxsysVector(velocity_);
                Eigen::Index axis;
                direction.cwiseAbs().maxCoeff(&axis);
                const Real axialSpeed = std::copysign(source_.speed_, direction[axis]);
                const SPH::Vecd alignedDirection = axialSpeed < 0 ? -direction : direction;
                const SPH::Vecd rotationAxis = SPH::Vecd::Unit(axis).cross(alignedDirection);
                SPH::Rotation3d rotation = SPH::Rotation3d::Identity();
                if (rotationAxis.squaredNorm() > 0)
                {
                    rotation = SPH::Rotation3d(std::atan2(rotationAxis.norm(), alignedDirection[axis]),
                                               rotationAxis.normalized());
                }

                SPH::Vecd halfSize = SPH::Vecd::Constant(source_.radius_);
                halfSize[axis] = 0.5 * bufferLayers_ * spacing;
                const Vec3 center = source_.outletCenter_ - (0.5 * bufferLayers_ * layerPeriod_) * velocity_;
                nozzle_ = std::make_unique<SPH::SingleVariable<SPH::OrientedBox>>(
                    "JetInlet", static_cast<int>(axis), SPH::Transform(rotation, toSphinxsysVector(center)), halfSize);
                VelocityCondition condition(*this, axialSpeed);
                velocityKernel_.emplace(CpuExecutionPolicy{}, condition);
            }

            /// Impose the native velocity only on unreleased disks, using their current sorted rows.
            void updateVelocity(const SPH::UnsignedInt* sortedRows)
            {
                for (auto layer = releasedLayers_; layer < layerStarts_.size(); ++layer)
                {
                    const auto start = layerStarts_[layer];
                    for (std::size_t point = 0; point < section_.size(); ++point)
                    {
                        velocityKernel_->update(sortedRows[start + point]);
                    }
                }
            }

            /// The first particle center starts half a spacing upstream of the outlet.
            Real nextEventTime() const noexcept
            {
                if (layerStarts_.empty())
                {
                    return source_.startTime_;
                }
                if (releasedLayers_ == layerCount_)
                {
                    return std::numeric_limits<Real>::infinity();
                }
                return source_.startTime_ + (releasedLayers_ + 0.5) * layerPeriod_;
            }

        private:
            SPH::FluidBody* fluid_{}; ///< Borrowed while the native boundary is active.
            std::unique_ptr<SPH::SingleVariable<SPH::OrientedBox>> nozzle_; ///< Stable CK frame across sorting.
            std::optional<VelocityCondition::UpdateKernel> velocityKernel_; ///< Bound to the reserved fluid arrays.
        };

        /// Build sections in each nozzle's own plane and recover the layer order after native sorting.
        std::vector<JetInlet> initializeJets(const std::vector<FluidJet>& jets, const FluidProperties& properties,
                                             const FluidConfig& config, const SPHBackendFastStartData* saved)
        {
            const Real spacing = properties.spacing_;
            const Real maxRows = std::numeric_limits<SPH::UnsignedInt>::max() - 1;
            std::vector<JetInlet> inlets;
            for (const auto& jet : jets)
            {
                Vec3 axis = jet.direction_;
                if (!isFinite(jet.outletCenter_) || !tryNormalize(axis) || !isPositiveFinite(jet.radius_) ||
                    !isPositiveFinite(jet.speed_) || !isFinite(jet.startTime_) || jet.startTime_ < 0 ||
                    !isPositiveFinite(jet.duration_) || !isFinite(jet.startTime_ + jet.duration_))
                {
                    throw std::invalid_argument("Invalid SPH jet outlet, direction, radius, speed or timing.");
                }
                // The common spacing and prescribed speed are positive. Count only complete layers.
                const Real lengthInLayers = jet.speed_ * jet.duration_ / spacing;
                const Real radius = jet.radius_ / spacing;
                const Real layers = std::floor(lengthInLayers + 8 * std::numeric_limits<Real>::epsilon() * lengthInLayers);
                if (layers < 1 || layers > maxRows || radius * radius * layers > maxRows)
                {
                    throw std::invalid_argument("An SPH jet must supply at least one layer within native capacity.");
                }
                auto& inlet = inlets.emplace_back();
                inlet.source_ = jet;
                inlet.velocity_ = jet.speed_ * axis;
                inlet.layerPeriod_ = spacing / jet.speed_;
                inlet.layerCount_ = static_cast<std::size_t>(layers);
                inlet.bufferLayers_ = static_cast<std::size_t>(
                    std::min(layers, std::ceil(2 * properties.smoothingLength_ / spacing) + 1));
                if (!(jet.startTime_ + 0.5 * inlet.layerPeriod_ > jet.startTime_))
                {
                    throw std::invalid_argument("The jet layer interval is too small for the selected start time.");
                }

                const Vec3 tangent = normalizedOrZero(cross(axis, std::abs(axis.x) < 0.9 ? Vec3::unitX() : Vec3::unitY()));
                const Vec3 bitangent = cross(axis, tangent);
                const Real radiusSquared = radius * radius * (1 + 8 * std::numeric_limits<Real>::epsilon());
                const int limit = static_cast<int>(std::ceil(radius));
                for (int j = -limit; j <= limit; ++j)
                {
                    for (int i = -limit; i <= limit; ++i)
                    {
                        if (Real(i) * i + Real(j) * j > radiusSquared)
                        {
                            continue;
                        }
                        const Vec3 point = jet.outletCenter_ + spacing * (i * tangent + j * bitangent);
                        const Real depth = inlet.layerCount_ > inlet.bufferLayers_ ? inlet.bufferLayers_ :
                                                                                 inlet.bufferLayers_ - 0.5;
                        if (!isInsideDomain(point, config) || !isInsideDomain(point - depth * spacing * axis, config))
                        {
                            throw std::invalid_argument("The SPH domain must contain the outlet and its inlet layers.");
                        }
                        inlet.section_.push_back(point);
                    }
                }
            }
            if (!saved || inlets.empty())
            {
                return inlets;
            }

            // Published rows are in original ID order even after a native sort.
            const auto& rows = saved->published_.fluid_;
            for (std::size_t id = 0; id < rows.size();)
            {
                const auto& first = rows[id];
                if (first.jetIndex_ < 0)
                {
                    ++id;
                    continue;
                }
                auto& inlet = inlets.at(first.jetIndex_);
                if (inlet.section_.size() > rows.size() - id || inlet.layerStarts_.size() >= inlet.layerCount_ ||
                    (!first.isJetInlet_ && inlet.releasedLayers_ != inlet.layerStarts_.size()))
                {
                    throw std::invalid_argument("Invalid SPH jet layer in checkpoint.");
                }
                inlet.layerStarts_.push_back(id);
                inlet.releasedLayers_ += !first.isJetInlet_;
                for (std::size_t i = 0; i < inlet.section_.size(); ++i, ++id)
                {
                    if (rows[id].jetIndex_ != first.jetIndex_ || rows[id].isJetInlet_ != first.isJetInlet_)
                    {
                        throw std::invalid_argument("Inconsistent SPH jet particle provenance in checkpoint.");
                    }
                }
            }
            for (const auto& inlet : inlets)
            {
                const auto expected = saved->nativeTime_ < inlet.source_.startTime_ ? 0 :
                    std::min(inlet.layerCount_, inlet.releasedLayers_ + inlet.bufferLayers_);
                if (inlet.layerStarts_.size() != expected || inlet.nextEventTime() <= saved->nativeTime_)
                {
                    throw std::invalid_argument("Invalid SPH jet progress in checkpoint.");
                }
            }
            return inlets;
        }
    } // namespace

    struct SPHBackend::Impl
    {
        tbb::task_arena cpuArena_;
        using PendingAcousticStep = SPHFastStartPendingAcousticStep;

        Impl(const FluidConfig& config,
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
              initialWallMotions_(initialWallMotions), fixedOwnerTorqueCenters_(initialWallMotions.size())
        {
            cpuArena_.execute([&]
            {
                inlets_ = initializeJets(jets, properties, config, saved);
                published_.jetCount_ = inlets_.size();
                initializeBodies(config, properties, fluid, initialWallMotions, gravity, timeOrigin, saved);
            });
        }

        void initializeBodies(const FluidConfig& config,
                              const FluidProperties& properties,
                              const std::vector<FluidParticleInput>& fluid,
                              const std::vector<WallMotion>& initialWallMotions,
                              const Vec3& gravity,
                              Real timeOrigin,
                              const SPHBackendFastStartData* saved)
        {
            // Input validation guarantees positive finite spacing and reference density.
            const Real smoothingRatio = properties.smoothingLength_ / properties.spacing_;
            fluid_.defineAdaptationRatios(smoothingRatio);
            const Real referenceDensity = properties.referenceDensity_;
            equationOfState_ = &fluid_.defineMatterMaterial<SPH::WeaklyCompressibleFluid>(
                referenceDensity, properties.soundSpeed_);
            fluid_.addMaterialProperty<SPH::Viscosity>(properties.dynamicViscosity_);

            std::vector<detail::ParticlePositionAndVolume> points;
            points.reserve(fluid.size());
            for (const auto& particle : fluid)
            {
                const Real volume = particle.mass_ / referenceDensity;
                points.push_back({toSphinxsysVector(particle.position_), volume});
            }
            // Keep one spare row because the pinned backend treats a completely full buffer as exhausted.
            std::size_t reserve = inlets_.empty() ? 0 : 1;
            for (const auto& inlet : inlets_)
            {
                const auto remainingLayers = inlet.layerCount_ - inlet.layerStarts_.size();
                const auto available = std::numeric_limits<SPH::UnsignedInt>::max() - fluid.size() - reserve;
                // Each section includes its center.
                if (remainingLayers > available / inlet.section_.size())
                {
                    throw std::length_error("The SPH jet supply exceeds native particle capacity.");
                }
                reserve += remainingLayers * inlet.section_.size();
            }
            fluidRows_ = &fluid_.generateParticles<SPH::BaseParticles, detail::ParticlePositionsAndVolumes>(
                points, static_cast<SPH::UnsignedInt>(reserve));
            if (fluidRows_->TotalRealParticles() != fluid.size())
            {
                throw std::runtime_error("The SPHinXsys backend generated a different fluid particle count.");
            }

            std::vector<std::size_t> fixed;
            std::vector<std::size_t> moving;
            wallRadii_.resize(initialWallMotions.size());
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
                    fixedOwnerTorqueCenters_[sample.ownerIndex_] = initialWallMotions[sample.ownerIndex_].position_;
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
                fluid_, gravity, config.referenceVelocity_, config.kernelCorrection_);
            if (properties.surfaceTension_ > 0)
            {
                surfaceTension_ = std::make_unique<detail::SPHSurfaceTension>(
                    fluid_, dynamics_->inner_, properties, !inlets_.empty());
            }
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
            compression_ = fluidRows_->getVariableDataByName<SPH::Real>("Compression");
            for (auto& inlet : inlets_)
            {
                inlet.bindVelocityCondition(fluid_, properties.spacing_);
            }
            candidateWallLoads_.reserve(initialWallMotions.size());
            if (saved)
            {
                restoreFastStart(*saved);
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

            injectJetParticles(0);
            if (fluidRows_->TotalRealParticles() > 0)
            {
                dynamics_->gravityForce_.exec();
                refreshRelations(true);
            }
            else if (fixedWall_)
            {
                fixedWall_->refreshWallCellList();
            }
            published_.wallLoads_.reserve(initialWallMotions.size());
            published_.DEMEndpointTime_ = timeOrigin;
            published_.acceptedTime_ = timeOrigin;
            published_.positionCommitTime_ = timeOrigin;
        }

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
                while (inlet.layerStarts_.size() < target)
                {
                    const auto layer = inlet.layerStarts_.size();
                    inlet.layerStarts_.push_back(oldCount + newRows.size());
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
                    restoreCheckpointColumn(*fluidRows_, newRows, name, member, oldCount);
                }, config_.kernelCorrection_, properties_.surfaceTension_ > 0);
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
            auto* sorted = fluidRows_->ParticleSortedIds();
            for (SPH::UnsignedInt row = 0; row < fluidRows_->TotalRealParticles(); ++row)
            {
                sorted[originalId_[row]] = row;
            }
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
            if (advectionElapsed_ == 0)
            {
                // The standalone API can leave this step pending. Preserve the accepted density
                // before the next window regularizes the native fluid columns.
                result();
            }
            return prepareStep(walls);
        }

        /// Prepares native dynamics on the CPU arena with all lifecycle and wall-count preconditions established.
        /// @param walls One motion per configured wall owner at the acoustic start.
        /// @param acousticLimit Native estimate already evaluated for the current fluid state [s].
        /// @return The prepared acoustic step duration [s].
        Real prepareStep(const std::vector<WallMotion>& walls, Real acousticLimit = 0)
        {
            PendingAcousticStep step;
            step.startTime_ = published_.acceptedTime_;
            step.ownerTorqueCenters_.reserve(walls.size());
            for (std::size_t index = 0; index < walls.size(); ++index)
            {
                step.ownerTorqueCenters_.push_back(fixedOwnerTorqueCenters_[index].value_or(walls[index].position_));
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
                        movingWall_->updateWallKinematics<true>(wallSamples_, walls, newWindow);
                    }
                    if (newWindow)
                    {
                        if (advectionStepIndex_ != 0 || !inlets_.empty())
                        {
                            refreshRelations(false);
                        }
                        else if (movingWall_)
                        {
                            // The first supplied wall pose may differ from the initialization pose.
                            movingWall_->refreshWallCellList();
                            movingWall_->refreshRelations();
                        }
                        dynamics_->compressionSummation_.exec();
                        dynamics_->regularizeDensity_.exec();
                        dynamics_->advectionSetup_.exec();
                        advectionDt_ = dynamics_->advectionTimeStep_.exec();
                        if (!(advectionDt_ > 0))
                        {
                            throw std::runtime_error("The SPHinXsys advection window must be positive.");
                        }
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
                            advectionDt_ = std::min(advectionDt_, surfaceTension_->timeStepLimit());
                        }
                    }

                    // Viscosity can change the acceleration limit when opening a window.
                    step.dt_ = newWindow || acousticLimit == 0 ? dynamics_->acousticTimeStep_.exec() : acousticLimit;
                    Real speedBound = 0;
                    if (movingWall_)
                    {
                        for (std::size_t owner = 0; owner < walls.size(); ++owner)
                        {
                            if (!fixedOwnerTorqueCenters_[owner])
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

        void advancePreparedStep(Real DEMEndpointTime)
        {
            requireHealthy();
            if (!pending_)
            {
                throw std::logic_error("Prepare a SPHinXsys acoustic step before advancing it.");
            }
            if (!isFinite(DEMEndpointTime) || DEMEndpointTime < published_.DEMEndpointTime_ ||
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
            const Real endTime = step.endTime_;
            if (endTime > DEMEndpointTime)
            {
                return std::nullopt;
            }

            try
            {
                return cpuArena_.execute([&]
                {
                    const bool hasFluid = fluidRows_->TotalRealParticles() != 0;
                    if (hasFluid)
                    {
                        std::visit([&](auto& operators)
                        {
                            operators.advanceMomentum(step.dt_);
                            for (auto& inlet : inlets_)
                            {
                                inlet.updateVelocity(fluidRows_->ParticleSortedIds());
                            }
                            operators.advanceDensity(step.dt_);
                        }, dynamics_->interactions_);
                    }
                    collectWallLoads(candidateWallLoads_, step);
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
                            dynamics_->updatePosition_.exec();
                            ++advectionStepIndex_;
                        }
                        advectionElapsed_ = 0;
                        if (injectionDue)
                        {
                            injectJetParticles(event);
                        }
                        if (hasFluid && advectionStepIndex_ % k_sortInterval == 0)
                        {
                            dynamics_->sort_.exec();
                            updateJetRowIndices();
                        }
                    }
                    else if (!hasFluid)
                    {
                        advectionElapsed_ = 0;
                    }
                    published_.wallLoads_.swap(candidateWallLoads_);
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

        std::optional<Real> preparedAcousticTimeStep() const noexcept
        {
            if (!failed_ && pending_)
            {
                return pending_->dt_;
            }
            return std::nullopt;
        }

        Real acceptedTime() const noexcept { return published_.acceptedTime_; }

        const std::vector<WallLoad>& wallLoads() const noexcept { return published_.wallLoads_; }

        /// Materializes particle fields only when a reader requests the accepted fluid state.
        const SPHCouplingResult& result()
        {
            if (fluidSnapshotDirty_)
            {
                requireHealthy();
                published_.fluid_.resize(fluidRows_->TotalRealParticles());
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
            saved.published_ = result();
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
            const bool current = inlets_.empty() || advectionElapsed_ > 0 || (pending_ && fluidCount > 0);
            captureCheckpointRelation(saved.innerRelation_, dynamics_->inner_, fluidCount, current);
            if (fixedWall_)
            {
                fixedWall_->captureFastStart(saved.fixedWall_, fluidCount, current);
            }
            if (movingWall_)
            {
                movingWall_->captureFastStart(saved.movingWall_, fluidCount, current);
            }
            data = std::move(saved);
        }

    private:
        friend class SPHBackend;

        void restoreFastStart(const SPHBackendFastStartData& saved)
        {
            visitFluidCheckpointColumns([&](const char* name, auto member)
            {
                restoreCheckpointColumn(*fluidRows_, saved.fluid_, name, member);
            }, config_.kernelCorrection_, properties_.surfaceTension_ > 0);
            restoreCheckpointRelation(dynamics_->inner_, saved.innerRelation_);
            if (fixedWall_)
            {
                fixedWall_->restoreFastStart(saved.fixedWall_);
                // Subsequent native relation refreshes reuse the fixed group's cell list.
                fixedWall_->refreshWallCellList();
            }
            if (movingWall_)
            {
                movingWall_->restoreFastStart(saved.movingWall_);
                dynamics_->fluidCellListUpdate_.exec();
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

        void refreshRelations(bool first)
        {
            dynamics_->fluidCellListUpdate_.exec();
            if (first && fixedWall_)
            {
                fixedWall_->refreshWallCellList();
            }
            if (movingWall_)
            {
                movingWall_->refreshWallCellList();
            }
            dynamics_->updateInner_.exec();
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
            // Preserve the original input density exactly until the first acoustic step is accepted.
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
        std::vector<std::optional<Vec3>> fixedOwnerTorqueCenters_;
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
        const auto properties = validateInputs(config, fluid, walls, initialWallMotions, gravity, timeOrigin,
                                                false, !jets.empty());
        const std::scoped_lock lock(nativeInitialization);
        initializeSphinxsysIO();
        impl_ = std::make_unique<Impl>(config, properties, fluid, walls, initialWallMotions, gravity, timeOrigin,
                                      cpuThreadCount, jets);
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
        const Real limit = impl_->cpuArena_.execute([&] { return impl_->dynamics_->acousticTimeStep_.exec(); });
        if (impl_->surfaceTension_)
        {
            const Real remaining = impl_->surfaceTension_->timeStepLimit() - impl_->advectionElapsed_;
            return std::min({limit, untilInjection, remaining});
        }
        return std::min(limit, untilInjection);
    }

    Real SPHBackend::advanceCouplingStep(
        const std::vector<WallMotion>& walls, Real DEMEndpointTime, Real acousticLimit, Real demTimeStep)
    {
        if (!impl_->pending_)
        {
            impl_->prepareStep(walls, acousticLimit);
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
        return impl_->advancePreparedStepIfReady(DEMEndpointTime).value();
    }

    void SPHBackend::publishCouplingLoads(std::vector<WallLoad>& loads)
    {
        impl_->published_.wallLoads_.swap(loads);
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
        validateNativeCheckpoint(data, makeCheckpointFluidInputs(data));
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
        const auto fluid = makeCheckpointFluidInputs(data);
        validateNativeCheckpoint(data, fluid);
        const std::scoped_lock lock(nativeInitialization);
        initializeSphinxsysIO();
        impl_ = std::make_unique<Impl>(data.config_,
                                       data.properties_,
                                       fluid,
                                       data.wallSamples_,
                                       data.initialWallMotions_,
                                       data.gravity_,
                                       data.published_.acceptedTime_,
                                       cpuThreadCount,
                                       data.jets_,
                                       &data);
    }
} // namespace fundem
