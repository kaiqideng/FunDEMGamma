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
                addPositionAndVolumetricMeasure(point.position, point.volume);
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
        using CellList = SPH::UpdateCellLinkedList<CpuExecutionPolicy, SPH::RealBody>;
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
            visit("OriginalID", &Row::originalId);
            visit("Position", &Row::position);
            visit("Velocity", &Row::velocity);
            visit("Displacement", &Row::displacement);
            visit("Force", &Row::force);
            visit("ForcePrior", &Row::forcePrior);
            visit("GravityForceCK", &Row::gravityForce);
            visit("PreviousGravityForceCK", &Row::previousGravityForce);
            visit("ViscousForce", &Row::viscousForce);
            visit("PreviousViscousForce", &Row::previousViscousForce);
            if (hasSurfaceTension)
            {
                visit("PreviousSurfaceTensionForce", &Row::previousSurfaceTensionForce);
            }
            visit("Mass", &Row::mass);
            visit("Density", &Row::density);
            visit("Pressure", &Row::pressure);
            visit("VolumetricMeasure", &Row::volume);
            visit("VolumetricMeasureRef", &Row::referenceVolume);
            visit("Compression", &Row::compression);
            visit("CompressionRate", &Row::compressionRate);
            if (correction == KernelCorrection::Linear)
            {
                visit("LinearCorrectionMatrix", &Row::linearCorrectionMatrix);
            }
        }

        template <class t_visit>
        void visitWallCheckpointColumns(t_visit visit)
        {
            using Row = SPHFastStartWallRow;
            visit("Position", &Row::position);
            visit("NormalDirection", &Row::normal);
            visit("Velocity", &Row::velocity);
            visit("Acceleration", &Row::acceleration);
            visit("Force", &Row::force);
            visit("ForcePrior", &Row::forcePrior);
            visit("PressureForceFromFluid", &Row::pressureForce);
            visit("PreviousPressureForceFromFluid", &Row::previousPressureForce);
            visit("ViscousForceFromFluid", &Row::viscousForce);
            visit("PreviousViscousForceFromFluid", &Row::previousViscousForce);
        }

        /// Captures the active portion of the native relation's ordered compressed rows.
        template <class t_relation>
        void captureCheckpointRelation(SPHFastStartRelation& saved, t_relation& relation,
                                       std::size_t sourceCount, bool current)
        {
            // At a closed jet window the previous offsets can be shorter than the new population.
            if (!current)
            {
                saved.offsets.assign(sourceCount + 1, 0);
                return;
            }
            const auto* offsets = relation.dvParticleOffset()->Data();
            const auto* neighbors = relation.dvNeighborIndex()->Data();
            saved.offsets.assign(offsets, offsets + sourceCount + 1);
            saved.neighbors.assign(neighbors, neighbors + saved.offsets.back());
        }

        /// Restores validated compressed rows and refreshes native views if the indices reallocate.
        template <class t_relation>
        void restoreCheckpointRelation(t_relation& relation, const SPHFastStartRelation& saved)
        {
            auto* indices = relation.dvNeighborIndex();
            if (saved.neighbors.size() > indices->getSize())
            {
                indices->reallocateData(CpuExecutionPolicy{}, static_cast<SPH::UnsignedInt>(saved.neighbors.size()));
                relation.resetComputingKernelUpdated();
            }
            std::copy(saved.offsets.begin(), saved.offsets.end(), relation.dvParticleOffset()->Data());
            std::copy(saved.neighbors.begin(), saved.neighbors.end(), indices->Data());
        }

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
            const std::array<std::pair<Real FluidProperties::*, const char*>, 6> fields{{
                {&FluidProperties::spacing, "spacing"},
                {&FluidProperties::smoothingLength, "smoothing length"},
                {&FluidProperties::referenceDensity, "reference density"},
                {&FluidProperties::soundSpeed, "sound speed"},
                {&FluidProperties::dynamicViscosity, "dynamic viscosity"},
                {&FluidProperties::surfaceTension, "surface tension"},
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
            const Vec3 extent = config.domainMaximum - config.domainMinimum;
            if (!isFinite(config.domainMinimum) || !isFinite(config.domainMaximum) || !isFinite(extent) ||
                extent.x <= 0 || extent.y <= 0 || extent.z <= 0 || !isFinite(gravity) ||
                !isFinite(config.referenceVelocity) || config.referenceVelocity < 0 || !isFinite(timeOrigin))
            {
                throw std::invalid_argument("SPHinXsys requires finite domain bounds, gravity, and time settings.");
            }
            if ((fluid.empty() && !hasJets) || fluid.size() > std::numeric_limits<SPH::UnsignedInt>::max() ||
                walls.size() > std::numeric_limits<SPH::UnsignedInt>::max())
            {
                throw std::invalid_argument("SPHinXsys requires a representable, nonempty fluid population.");
            }

            const FluidProperties properties = fluid.empty() ? config.defaultProperties :
                fluid.front().properties.value_or(config.defaultProperties);
            if (!isPositiveFinite(properties.spacing) || !isPositiveFinite(properties.smoothingLength) ||
                !isPositiveFinite(properties.referenceDensity) || !isPositiveFinite(properties.soundSpeed) ||
                !isFinite(properties.dynamicViscosity) || properties.dynamicViscosity < 0 ||
                !isFinite(properties.surfaceTension) || properties.surfaceTension < 0 ||
                !isFinite(config.defaultProperties.surfaceTension) || config.defaultProperties.surfaceTension < 0)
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
                const bool validPosition = restoring ? isFinite(particle.position) : isInsideDomain(particle.position, config);
                if (!validPosition || !isFinite(particle.velocity) ||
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

        std::vector<FluidParticleInput> makeCheckpointFluidInputs(const SPHBackendFastStartData& data)
        {
            std::vector<FluidParticleInput> fluid;
            fluid.reserve(data.fluid.size());
            for (const auto& row : data.fluid)
            {
                fluid.push_back({row.position, row.velocity, row.mass, row.density, data.properties});
            }
            return fluid;
        }

        void validateCheckpointRelation(const SPHFastStartRelation& relation,
                                        std::size_t sourceCount, std::size_t targetCount)
        {
            if (relation.offsets.size() != sourceCount + 1 || relation.offsets.front() != 0 ||
                relation.offsets.back() != relation.neighbors.size() ||
                relation.neighbors.size() > std::numeric_limits<SPH::UnsignedInt>::max() ||
                !std::is_sorted(relation.offsets.begin(), relation.offsets.end()) ||
                std::any_of(relation.neighbors.begin(), relation.neighbors.end(),
                            [targetCount](std::size_t index) { return index >= targetCount; }))
            {
                throw std::invalid_argument("Invalid native SPH checkpoint relation.");
            }
        }

        void validateCheckpointWallGroup(const SPHFastStartWallGroup& group,
                                         std::size_t wallCount, std::size_t fluidCount)
        {
            if (group.rows.size() != wallCount)
            {
                throw std::invalid_argument("The native SPH checkpoint wall group has the wrong particle count.");
            }
            if (wallCount == 0)
            {
                if (!group.fluidToWall.offsets.empty() || !group.fluidToWall.neighbors.empty() ||
                    !group.wallToFluid.offsets.empty() || !group.wallToFluid.neighbors.empty())
                {
                    throw std::invalid_argument("An absent native SPH wall group has checkpoint relations.");
                }
                return;
            }
            validateCheckpointRelation(group.fluidToWall, fluidCount, wallCount);
            validateCheckpointRelation(group.wallToFluid, wallCount, fluidCount);
            for (const auto& row : group.rows)
            {
                const Real normalNorm = normSquared(row.normal);
                if (!isFinite(row.position) || !isFinite(normalNorm) || std::abs(normalNorm - 1) > k_unitTolerance ||
                    !isFinite(row.velocity) || !isFinite(row.acceleration) || !isFinite(row.force) ||
                    !isFinite(row.forcePrior) || !isFinite(row.pressureForce) || !isFinite(row.previousPressureForce) ||
                    !isFinite(row.viscousForce) || !isFinite(row.previousViscousForce))
                {
                    throw std::invalid_argument("Invalid native SPH checkpoint wall particle state.");
                }
            }
        }

        void validateNativeCheckpoint(const SPHBackendFastStartData& data, const std::vector<FluidParticleInput>& fluid)
        {
            const auto& published = data.published;
            validateInputs(data.config, fluid, data.wallSamples, data.initialWallMotions, data.gravity,
                           published.acceptedTime, true, !data.jets.empty());
            if (fluid.empty())
            {
                // An idle inlet has no active row against which to validate the saved material.
                requireMatchingProperties(data.properties, data.config.defaultProperties, 0);
            }
            const auto correction = data.config.kernelCorrection;
            if (correction != KernelCorrection::None && correction != KernelCorrection::Linear)
            {
                throw std::invalid_argument("Unknown SPH checkpoint kernel gradient correction.");
            }
            if (fluid.size() >= std::numeric_limits<SPH::UnsignedInt>::max() ||
                data.wallSamples.size() >= std::numeric_limits<SPH::UnsignedInt>::max() ||
                published.fluid.size() != fluid.size() || published.jetCount != data.jets.size() ||
                (fluid.empty() && data.advectionElapsed != 0))
            {
                throw std::invalid_argument("Invalid native SPH checkpoint population or publication size.");
            }
            if (!isFinite(data.nativeTime) || data.nativeTime < 0 || !isFinite(published.DEMEndpointTime) ||
                !isFinite(published.positionCommitTime) || published.positionCommitTime > published.acceptedTime ||
                published.acceptedTime > published.DEMEndpointTime || !isFinite(data.advectionElapsed) ||
                data.advectionElapsed < 0 || !(data.advectionTimeStep >= 0) ||
                (data.advectionElapsed > 0 && data.advectionElapsed >= data.advectionTimeStep))
            {
                throw std::invalid_argument("Invalid native SPH checkpoint clocks or advection window.");
            }

            const std::size_t ownerCount = data.initialWallMotions.size();
            if (data.pending)
            {
                const auto& step = *data.pending;
                if (step.startTime != published.acceptedTime || !isPositiveFinite(step.dt) ||
                    !isFinite(step.endTime) || step.endTime <= step.startTime || step.endTime != step.startTime + step.dt ||
                    !(data.advectionTimeStep > 0) || step.ownerTorqueCenters.size() != ownerCount ||
                    std::any_of(step.ownerTorqueCenters.begin(), step.ownerTorqueCenters.end(),
                                [](const Vec3& center) { return !isFinite(center); }))
                {
                    throw std::invalid_argument("Invalid pending acoustic step in the native SPH checkpoint.");
                }
            }

            std::vector<bool> seen(fluid.size());
            for (std::size_t index = 0; index < fluid.size(); ++index)
            {
                const auto& row = data.fluid[index];
                const auto& visible = published.fluid[index];
                if (visible.jetIndex < -1 || (visible.jetIndex == -1 && visible.isJetInlet) ||
                    (visible.jetIndex >= 0 && static_cast<std::size_t>(visible.jetIndex) >= data.jets.size()) ||
                    row.originalId >= fluid.size() || seen[row.originalId] || visible.originalId != index ||
                    !isFinite(row.displacement) || !isFinite(row.force) || !isFinite(row.forcePrior) ||
                    !isFinite(row.gravityForce) || !isFinite(row.previousGravityForce) ||
                    !isFinite(row.viscousForce) || !isFinite(row.previousViscousForce) ||
                    !isFinite(row.previousSurfaceTensionForce) ||
                    (data.properties.surfaceTension == 0 && row.previousSurfaceTensionForce != Vec3{}) ||
                    !isFinite(row.pressure) ||
                    !isPositiveFinite(row.volume) || !isPositiveFinite(row.referenceVolume) ||
                    !isPositiveFinite(row.compression) || !isFinite(row.compressionRate) ||
                    !isFinite(row.linearCorrectionMatrix) || !isFinite(visible.position) || !isFinite(visible.velocity) ||
                    !isPositiveFinite(visible.density) || !isFinite(visible.pressure))
                {
                    throw std::invalid_argument("Invalid native SPH checkpoint fluid particle state or identity.");
                }
                seen[row.originalId] = true;
            }
            if (!published.wallLoads.empty() && published.wallLoads.size() != ownerCount)
            {
                throw std::invalid_argument("The native SPH checkpoint has the wrong number of accepted wall loads.");
            }
            for (const auto& load : published.wallLoads)
            {
                if (!isFinite(load.force) || !isFinite(load.torque) || !isFinite(load.torqueCenter) ||
                    load.sampleTime != published.acceptedTime || !isFinite(load.wallMotionTime) ||
                    load.wallMotionTime >= load.sampleTime)
                {
                    throw std::invalid_argument("Invalid accepted wall load in the native SPH checkpoint.");
                }
            }

            const auto movingCount = static_cast<std::size_t>(std::count_if(data.wallSamples.begin(), data.wallSamples.end(),
                [](const WallSample& sample) { return sample.moving; }));
            validateCheckpointRelation(data.innerRelation, fluid.size(), fluid.size());
            validateCheckpointWallGroup(data.fixedWall, data.wallSamples.size() - movingCount, fluid.size());
            validateCheckpointWallGroup(data.movingWall, movingCount, fluid.size());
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
                    transformWallSample(position, normal, velocity, acceleration, sample, motions[sample.ownerIndex]);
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

            void captureFastStart(SPHFastStartWallGroup& group, std::size_t fluidCount, bool current) const
            {
                const std::size_t wallCount = sampleIndices_.size();
                group.rows.resize(wallCount);
                visitWallCheckpointColumns([&](const char* name, auto member)
                {
                    captureCheckpointColumn(group.rows, *particles_, name, member);
                });
                captureCheckpointRelation(group.fluidToWall, *fluidToWall_, fluidCount, current);
                captureCheckpointRelation(group.wallToFluid, *wallToFluid_, wallCount, current);
            }

            void restoreFastStart(const SPHFastStartWallGroup& group)
            {
                visitWallCheckpointColumns([&](const char* name, auto member)
                {
                    restoreCheckpointColumn(*particles_, group.rows, name, member);
                });
                restoreCheckpointRelation(*fluidToWall_, group.fluidToWall);
                restoreCheckpointRelation(*wallToFluid_, group.wallToFluid);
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
        /// Discrete circular section and stable particle-ID ranges of one finite inlet.
        class JetInlet
        {
        public:
            using RangeIdentifier = SPH::SPHBody;
            using VelocityCondition = SPH::fluid_dynamics::EmitterInflowConditionCK<JetInlet, SPH::ConstantInflowSpeed>;

            FluidJet source;
            Vec3 velocity;
            std::vector<Vec3> section;
            std::vector<std::size_t> layerStarts; ///< First original ID of each created layer.
            std::size_t layerCount{};
            std::size_t bufferLayers{};
            std::size_t releasedLayers{};
            Real layerPeriod{};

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
                const SPH::Vecd direction = toSphinxsysVector(velocity);
                Eigen::Index axis;
                direction.cwiseAbs().maxCoeff(&axis);
                const Real axialSpeed = std::copysign(source.speed, direction[axis]);
                const SPH::Vecd alignedDirection = axialSpeed < 0 ? -direction : direction;
                const SPH::Vecd rotationAxis = SPH::Vecd::Unit(axis).cross(alignedDirection);
                SPH::Rotation3d rotation = SPH::Rotation3d::Identity();
                if (rotationAxis.squaredNorm() > 0)
                {
                    rotation = SPH::Rotation3d(std::atan2(rotationAxis.norm(), alignedDirection[axis]),
                                               rotationAxis.normalized());
                }

                SPH::Vecd halfSize = SPH::Vecd::Constant(source.radius);
                halfSize[axis] = 0.5 * bufferLayers * spacing;
                const Vec3 center = source.outletCenter - (0.5 * bufferLayers * layerPeriod) * velocity;
                nozzle_ = std::make_unique<SPH::SingleVariable<SPH::OrientedBox>>(
                    "JetInlet", static_cast<int>(axis), SPH::Transform(rotation, toSphinxsysVector(center)), halfSize);
                VelocityCondition condition(*this, axialSpeed);
                velocityKernel_.emplace(CpuExecutionPolicy{}, condition);
            }

            /// Impose the native velocity only on unreleased disks, using their current sorted rows.
            void updateVelocity(const SPH::UnsignedInt* sortedRows)
            {
                for (auto layer = releasedLayers; layer < layerStarts.size(); ++layer)
                {
                    const auto start = layerStarts[layer];
                    for (std::size_t point = 0; point < section.size(); ++point)
                    {
                        velocityKernel_->update(sortedRows[start + point]);
                    }
                }
            }

            /// The first particle center starts half a spacing upstream of the outlet.
            Real nextEventTime() const noexcept
            {
                if (layerStarts.empty())
                {
                    return source.startTime;
                }
                if (releasedLayers == layerCount)
                {
                    return std::numeric_limits<Real>::infinity();
                }
                return source.startTime + (releasedLayers + 0.5) * layerPeriod;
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
            const Real spacing = properties.spacing;
            const Real maxRows = std::numeric_limits<SPH::UnsignedInt>::max() - 1;
            std::vector<JetInlet> inlets;
            for (const auto& jet : jets)
            {
                Vec3 axis = jet.direction;
                if (!isFinite(jet.outletCenter) || !tryNormalize(axis) || !isPositiveFinite(jet.radius) ||
                    !isPositiveFinite(jet.speed) || !isFinite(jet.startTime) || jet.startTime < 0 ||
                    !isPositiveFinite(jet.duration) || !isFinite(jet.startTime + jet.duration))
                {
                    throw std::invalid_argument("Invalid SPH jet outlet, direction, radius, speed or timing.");
                }
                // The common spacing and prescribed speed are positive. Count only complete layers.
                const Real lengthInLayers = jet.speed * jet.duration / spacing;
                const Real radius = jet.radius / spacing;
                const Real layers = std::floor(lengthInLayers + 8 * std::numeric_limits<Real>::epsilon() * lengthInLayers);
                if (layers < 1 || layers > maxRows || radius * radius * layers > maxRows)
                {
                    throw std::invalid_argument("An SPH jet must supply at least one layer within native capacity.");
                }
                auto& inlet = inlets.emplace_back();
                inlet.source = jet;
                inlet.velocity = jet.speed * axis;
                inlet.layerPeriod = spacing / jet.speed;
                inlet.layerCount = static_cast<std::size_t>(layers);
                inlet.bufferLayers = static_cast<std::size_t>(
                    std::min(layers, std::ceil(2 * properties.smoothingLength / spacing) + 1));
                if (!(jet.startTime + 0.5 * inlet.layerPeriod > jet.startTime))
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
                        const Vec3 point = jet.outletCenter + spacing * (i * tangent + j * bitangent);
                        const Real depth = inlet.layerCount > inlet.bufferLayers ? inlet.bufferLayers :
                                                                                 inlet.bufferLayers - 0.5;
                        if (!isInsideDomain(point, config) || !isInsideDomain(point - depth * spacing * axis, config))
                        {
                            throw std::invalid_argument("The SPH domain must contain the outlet and its inlet layers.");
                        }
                        inlet.section.push_back(point);
                    }
                }
            }
            if (!saved || inlets.empty())
            {
                return inlets;
            }

            // Published rows are in original ID order even after a native sort.
            const auto& rows = saved->published.fluid;
            for (std::size_t id = 0; id < rows.size();)
            {
                const auto& first = rows[id];
                if (first.jetIndex < 0)
                {
                    ++id;
                    continue;
                }
                auto& inlet = inlets.at(first.jetIndex);
                if (inlet.section.size() > rows.size() - id || inlet.layerStarts.size() >= inlet.layerCount ||
                    (!first.isJetInlet && inlet.releasedLayers != inlet.layerStarts.size()))
                {
                    throw std::invalid_argument("Invalid SPH jet layer in checkpoint.");
                }
                inlet.layerStarts.push_back(id);
                inlet.releasedLayers += !first.isJetInlet;
                for (std::size_t i = 0; i < inlet.section.size(); ++i, ++id)
                {
                    if (rows[id].jetIndex != first.jetIndex || rows[id].isJetInlet != first.isJetInlet)
                    {
                        throw std::invalid_argument("Inconsistent SPH jet particle provenance in checkpoint.");
                    }
                }
            }
            for (const auto& inlet : inlets)
            {
                const auto expected = saved->nativeTime < inlet.source.startTime ? 0 :
                    std::min(inlet.layerCount, inlet.releasedLayers + inlet.bufferLayers);
                if (inlet.layerStarts.size() != expected || inlet.nextEventTime() <= saved->nativeTime)
                {
                    throw std::invalid_argument("Invalid SPH jet progress in checkpoint.");
                }
            }
            return inlets;
        }
    } // namespace

    struct SPHBackend::Impl
    {
        tbb::task_arena cpuArena;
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
            : cpuArena(cpuThreadCount > 0 ? cpuThreadCount : tbb::task_arena::automatic),
              bounds_(toSphinxsysVector(config.domainMinimum), toSphinxsysVector(config.domainMaximum)),
              system_(bounds_, properties.spacing),
              fluid_(system_, SPH::makeShared<SPH::GeometricShapeBox>(bounds_, "Fluid")),
              config_(config), properties_(properties), gravity_(gravity), wallSamples_(walls),
              initialWallMotions_(initialWallMotions), fixedOwnerTorqueCenters_(initialWallMotions.size())
        {
            cpuArena.execute([&]
            {
                inlets_ = initializeJets(jets, properties, config, saved);
                published_.jetCount = inlets_.size();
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
            const Real smoothingRatio = properties.smoothingLength / properties.spacing;
            fluid_.defineAdaptationRatios(smoothingRatio);
            const Real referenceDensity = properties.referenceDensity;
            equationOfState_ = &fluid_.defineMatterMaterial<SPH::WeaklyCompressibleFluid>(
                referenceDensity, properties.soundSpeed);
            fluid_.addMaterialProperty<SPH::Viscosity>(properties.dynamicViscosity);

            std::vector<detail::ParticlePositionAndVolume> points;
            points.reserve(fluid.size());
            for (const auto& particle : fluid)
            {
                const Real volume = particle.mass / referenceDensity;
                points.push_back({toSphinxsysVector(particle.position), volume});
            }
            // Keep one spare row because the pinned backend treats a completely full buffer as exhausted.
            std::size_t reserve = inlets_.empty() ? 0 : 1;
            for (const auto& inlet : inlets_)
            {
                const auto remainingLayers = inlet.layerCount - inlet.layerStarts.size();
                const auto available = std::numeric_limits<SPH::UnsignedInt>::max() - fluid.size() - reserve;
                // Each section includes its center.
                if (remainingLayers > available / inlet.section.size())
                {
                    throw std::length_error("The SPH jet supply exceeds native particle capacity.");
                }
                reserve += remainingLayers * inlet.section.size();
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
                if (sample.moving)
                {
                    moving.push_back(index);
                    auto& radius = wallRadii_[sample.ownerIndex];
                    radius = std::max(radius, norm(sample.localPosition));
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
            if (properties.surfaceTension > 0)
            {
                surfaceTension_ = std::make_unique<detail::SPHSurfaceTension>(
                    fluid_, dynamics_->inner, properties, !inlets_.empty());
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
                inlet.bindVelocityCondition(fluid_, properties.spacing);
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
                velocity_[row] = toSphinxsysVector(fluid[row].velocity);
                mass[row] = fluid[row].mass;
                density_[row] = fluid[row].density;
                // Input validation guarantees positive finite reference density.
                compression_[row] = density_[row] / referenceDensity;
                pressure[row] = equationOfState_->getPressure(density_[row]);
            }

            injectJetParticles(0);
            if (fluidRows_->TotalRealParticles() > 0)
            {
                dynamics_->gravityForce.exec();
                refreshRelations(true);
            }
            else if (fixedWall_)
            {
                fixedWall_->refreshCellList();
            }
            published_.wallLoads.reserve(initialWallMotions.size());
            published_.DEMEndpointTime = timeOrigin;
            published_.acceptedTime = timeOrigin;
            published_.positionCommitTime = timeOrigin;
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
                if (!inlet.layerStarts.empty())
                {
                    ++inlet.releasedLayers;
                }
                const auto target = std::min(inlet.layerCount, inlet.releasedLayers + inlet.bufferLayers);
                const auto newCount = (target - inlet.layerStarts.size()) * inlet.section.size();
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
                const Real spacing = properties_.spacing;
                SPHFastStartFluidRow particle;
                particle.velocity = inlet.velocity;
                particle.density = properties_.referenceDensity;
                particle.compression = 1;
                particle.volume = particle.referenceVolume = spacing * spacing * spacing;
                particle.mass = particle.volume * particle.density;
                particle.forcePrior = particle.gravityForce = particle.previousGravityForce = particle.mass * gravity_;
                particle.linearCorrectionMatrix = Mat3::identity();
                std::vector<SPHFastStartFluidRow> newRows;
                newRows.reserve(newCount);
                while (inlet.layerStarts.size() < target)
                {
                    const auto layer = inlet.layerStarts.size();
                    inlet.layerStarts.push_back(oldCount + newRows.size());
                    const Real timeToOutlet = (layer + 0.5) * inlet.layerPeriod - (time - inlet.source.startTime);
                    for (const auto& point : inlet.section)
                    {
                        particle.originalId = oldCount + newRows.size();
                        particle.position = point - timeToOutlet * inlet.velocity;
                        newRows.push_back(particle);
                    }
                }
                visitFluidCheckpointColumns([&](const char* name, auto member)
                {
                    restoreCheckpointColumn(*fluidRows_, newRows, name, member, oldCount);
                }, config_.kernelCorrection, properties_.surfaceTension > 0);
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
                    const Real untilInjection = nextJetEvent() - system_.svPhysicalTime().getValue();
                    if (fluidRows_->TotalRealParticles() == 0)
                    {
                        // Wait without running a reduction on an empty fluid body.
                        step.dt = untilInjection;
                        step.endTime = step.startTime + step.dt;
                        advectionDt_ = step.dt;
                        pending_ = std::move(step);
                        return pending_->dt;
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
                            movingWall_->refreshCellList();
                            movingWall_->refreshRelations();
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
                                const auto axis = toSphinxsysVector(inlet.velocity / inlet.source.speed);
                                for (auto layer = inlet.releasedLayers; layer < inlet.layerStarts.size(); ++layer)
                                {
                                    surfaceTension_->constrainInlet(inlet.layerStarts[layer], inlet.section.size(), axis);
                                }
                            }
                            surfaceTension_->computeSurfaceNormal();
                            surfaceTension_->computeSurfaceTensionForce();
                            advectionDt_ = std::min(advectionDt_, surfaceTension_->timeStepLimit());
                        }
                    }

                    // Viscosity can change the acceleration limit when opening a window.
                    step.dt = newWindow || acousticLimit == 0 ? dynamics_->acousticTimeStep.exec() : acousticLimit;
                    Real speedBound = 0;
                    if (movingWall_)
                    {
                        for (std::size_t owner = 0; owner < walls.size(); ++owner)
                        {
                            if (!fixedOwnerTorqueCenters_[owner])
                            {
                                const auto& wall = walls[owner];
                                speedBound = std::max(speedBound, norm(wall.linearVelocity) +
                                                                norm(wall.angularVelocity) * wallRadii_[owner]);
                            }
                        }
                    }
                    const Real h = properties_.smoothingLength;
                    if (config_.referenceVelocity == 0)
                    {
                        // A quiescent start under gravity otherwise gives an effectively infinite window.
                        speedBound = std::max(speedBound, std::sqrt(h * norm(gravity_)));
                    }
                    if (speedBound > 0)
                    {
                        // A positive speed bounds the displacement of the fastest rotating wall sample.
                        const Real motionLimit = k_advectionCfl * h / speedBound;
                        step.dt = std::min(step.dt, motionLimit);
                        // A wall can accelerate mid-window. Keep a pending checkpoint's end after the
                        // elapsed time and commit the window as soon as the next substep is accepted.
                        const Real earliestEnd =
                            std::nextafter(advectionElapsed_, std::numeric_limits<Real>::infinity());
                        advectionDt_ = std::min(advectionDt_, std::max(motionLimit, earliestEnd));
                    }
                    else if (newWindow && config_.referenceVelocity == 0 && advectionStepIndex_ == 0)
                    {
                        advectionDt_ = std::min(advectionDt_, step.dt);
                    }
                    if (surfaceTension_)
                    {
                        // Only clip to the capillary deadline. A wall can shorten a native window mid-step.
                        step.dt = std::min(step.dt, surfaceTension_->timeStepLimit() - advectionElapsed_);
                    }
                    step.dt = std::min(step.dt, untilInjection);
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
                    const bool hasFluid = fluidRows_->TotalRealParticles() != 0;
                    if (hasFluid)
                    {
                        std::visit([&](auto& operators)
                        {
                            operators.advanceMomentum(step.dt);
                            for (auto& inlet : inlets_)
                            {
                                inlet.updateVelocity(fluidRows_->ParticleSortedIds());
                            }
                            operators.advanceDensity(step.dt);
                        }, dynamics_->interactions);
                    }
                    collectWallLoads(candidateWallLoads_, step);
                    auto& nativeTime = system_.svPhysicalTime();
                    const Real event = nextJetEvent();
                    const Real end = nativeTime.getValue() + step.dt;
                    const Real roundoff = 16 * std::numeric_limits<Real>::epsilon() * end;
                    const bool injectionDue = event <= end + roundoff;
                    nativeTime.setValue(injectionDue ? event : end);
                    advectionElapsed_ += step.dt;
                    const bool positionCommitted = injectionDue || advectionElapsed_ >= advectionDt_ ||
                        (surfaceTension_ && advectionElapsed_ + roundoff >= surfaceTension_->timeStepLimit());
                    if (positionCommitted)
                    {
                        if (hasFluid)
                        {
                            dynamics_->updatePosition.exec();
                            ++advectionStepIndex_;
                        }
                        advectionElapsed_ = 0;
                        if (injectionDue)
                        {
                            injectJetParticles(event);
                        }
                        if (hasFluid && advectionStepIndex_ % k_sortInterval == 0)
                        {
                            dynamics_->sort.exec();
                            updateJetRowIndices();
                        }
                    }
                    else if (!hasFluid)
                    {
                        advectionElapsed_ = 0;
                    }
                    published_.wallLoads.swap(candidateWallLoads_);
                    published_.DEMEndpointTime = DEMEndpointTime;
                    published_.acceptedTime = endTime;
                    if (positionCommitted)
                    {
                        published_.positionCommitTime = endTime;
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
                return pending_->dt;
            }
            return std::nullopt;
        }

        Real acceptedTime() const noexcept { return published_.acceptedTime; }

        const std::vector<WallLoad>& wallLoads() const noexcept { return published_.wallLoads; }

        /// Materializes particle fields only when a reader requests the accepted fluid state.
        const SPHCouplingResult& result()
        {
            if (fluidSnapshotDirty_)
            {
                requireHealthy();
                published_.fluid.resize(fluidRows_->TotalRealParticles());
                cpuArena.execute([&] { collectFluidState(published_.fluid); });
                fluidSnapshotDirty_ = false;
            }
            return published_;
        }

        void captureFastStart(SPHBackendFastStartData& data)
        {
            requireHealthy();
            SPHBackendFastStartData saved;
            saved.config = config_;
            for (const auto& inlet : inlets_)
            {
                saved.jets.push_back(inlet.source);
            }
            saved.properties = properties_;
            saved.gravity = gravity_;
            saved.wallSamples = wallSamples_;
            saved.initialWallMotions = initialWallMotions_;
            saved.published = result();
            saved.pending = pending_;
            saved.nativeTime = system_.svPhysicalTime().getValue();
            saved.advectionTimeStep = advectionDt_;
            saved.advectionElapsed = advectionElapsed_;
            saved.advectionStepIndex = advectionStepIndex_;
            const std::size_t fluidCount = fluidRows_->TotalRealParticles();
            saved.fluid.resize(fluidCount);
            visitFluidCheckpointColumns([&](const char* name, auto member)
            {
                captureCheckpointColumn(saved.fluid, *fluidRows_, name, member);
            }, config_.kernelCorrection, properties_.surfaceTension > 0);
            const bool current = inlets_.empty() || advectionElapsed_ > 0 || (pending_ && fluidCount > 0);
            captureCheckpointRelation(saved.innerRelation, dynamics_->inner, fluidCount, current);
            if (fixedWall_)
            {
                fixedWall_->captureFastStart(saved.fixedWall, fluidCount, current);
            }
            if (movingWall_)
            {
                movingWall_->captureFastStart(saved.movingWall, fluidCount, current);
            }
            data = std::move(saved);
        }

    private:
        friend class SPHBackend;

        void restoreFastStart(const SPHBackendFastStartData& saved)
        {
            visitFluidCheckpointColumns([&](const char* name, auto member)
            {
                restoreCheckpointColumn(*fluidRows_, saved.fluid, name, member);
            }, config_.kernelCorrection, properties_.surfaceTension > 0);
            restoreCheckpointRelation(dynamics_->inner, saved.innerRelation);
            if (fixedWall_)
            {
                fixedWall_->restoreFastStart(saved.fixedWall);
                // Subsequent native relation refreshes reuse the fixed group's cell list.
                fixedWall_->refreshCellList();
            }
            if (movingWall_)
            {
                movingWall_->restoreFastStart(saved.movingWall);
                dynamics_->cellList.exec();
            }
            updateJetRowIndices();
            published_ = saved.published;
            // Older checkpoints may have published a mid-step pressure alongside endpoint density.
            for (auto& row : published_.fluid)
            {
                row.pressure = equationOfState_->getPressure(row.density);
            }
            fluidSnapshotDirty_ = false;
            published_.wallLoads.reserve(initialWallMotions_.size());
            pending_ = saved.pending;
            system_.svPhysicalTime().setValue(saved.nativeTime);
            advectionDt_ = saved.advectionTimeStep;
            advectionElapsed_ = saved.advectionElapsed;
            advectionStepIndex_ = saved.advectionStepIndex;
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
            // Compression follows the native sort, unlike transient density and half-step pressure.
            // Preserve the original input density exactly until the first acoustic step is accepted.
            const bool initial = advectionStepIndex_ == 0 && advectionElapsed_ == 0;
            SPH::particle_for(CpuExecutionPolicy{}, SPH::IndexRange(0, rows.size()), [&](std::size_t row)
            {
                const auto id = static_cast<std::size_t>(originalId_[row]);
                const Real density = initial ? density_[row] : compression_[row] * properties_.referenceDensity;
                rows[id] = {id, fromSphinxsysVector(position_[row]), fromSphinxsysVector(velocity_[row]),
                            density, equationOfState_->getPressure(density)};
            });
            for (std::size_t index = 0; index < inlets_.size(); ++index)
            {
                const auto& inlet = inlets_[index];
                for (std::size_t layer = 0; layer < inlet.layerStarts.size(); ++layer)
                {
                    const auto start = inlet.layerStarts[layer];
                    for (std::size_t point = 0; point < inlet.section.size(); ++point)
                    {
                        auto& row = rows[start + point];
                        row.jetIndex = static_cast<int>(index);
                        row.isJetInlet = layer >= inlet.releasedLayers;
                    }
                }
            }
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
            return impl_->pending_->dt;
        }
        const Real untilInjection = impl_->nextJetEvent() - impl_->system_.svPhysicalTime().getValue();
        if (impl_->fluidRows_->TotalRealParticles() == 0)
        {
            return untilInjection;
        }
        const Real limit = impl_->cpuArena.execute([&] { return impl_->dynamics_->acousticTimeStep.exec(); });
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
        Real remaining = DEMEndpointTime - step.startTime;
        const Real roundoff = 8 * std::numeric_limits<Real>::epsilon() *
                              std::max({std::abs(DEMEndpointTime), std::abs(step.startTime),
                                        impl_->system_.svPhysicalTime().getValue(), step.dt});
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
        if (step.dt >= remaining - roundoff)
        {
            // Snap only the clock at a rounding tie. A shorter last step uses the actual remaining duration.
            if (step.dt > remaining + roundoff)
            {
                step.dt = remaining;
            }
            step.endTime = DEMEndpointTime;
        }
        return impl_->advancePreparedStepIfReady(DEMEndpointTime).value();
    }

    void SPHBackend::publishCouplingLoads(std::vector<WallLoad>& loads)
    {
        impl_->published_.wallLoads.swap(loads);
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
        impl_ = std::make_unique<Impl>(data.config, data.properties, fluid, data.wallSamples, data.initialWallMotions,
                                      data.gravity, data.published.acceptedTime, cpuThreadCount, data.jets, &data);
    }
} // namespace fundem
