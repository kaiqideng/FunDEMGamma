/// @file SPHFastStart.cpp
#include "SPHFastStart.h"

#include "data/AnimationOutput.h"
#include "data/FastStart.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

namespace fundem
{
    namespace
    {
        using namespace outputDetail;

        /// Describes a single typed column in a checkpoint table.
        template <class t_record, class t_value>
        struct Column
        {
            const char* name_;
            t_value t_record::* member_;
        };

        /// Pairs a stored dataset name with a record member.
        template <class t_record, class t_value>
        constexpr auto column(const char* name, t_value t_record::* member)
        {
            return Column<t_record, t_value>{name, member};
        }

        constexpr auto k_propertiesColumns = std::make_tuple(
            column("spacing", &FluidProperties::spacing_),
            column("smoothing_length", &FluidProperties::smoothingLength_),
            column("reference_density", &FluidProperties::referenceDensity_),
            column("sound_speed", &FluidProperties::soundSpeed_),
            column("dynamic_viscosity", &FluidProperties::dynamicViscosity_));

        constexpr auto k_jetColumns = std::make_tuple(
            column("outlet_center", &FluidJet::outletCenter_),
            column("direction", &FluidJet::direction_),
            column("radius", &FluidJet::radius_),
            column("speed", &FluidJet::speed_),
            column("start_time", &FluidJet::startTime_),
            column("duration", &FluidJet::duration_));

        constexpr auto k_wallSampleColumns = std::make_tuple(
            column("owner_index", &WallSample::ownerIndex_),
            column("local_position", &WallSample::localPosition_),
            column("local_normal", &WallSample::localNormal_),
            column("volume", &WallSample::volume_),
            column("moving", &WallSample::moving_));

        constexpr auto k_wallMotionColumns = std::make_tuple(
            column("position", &WallMotion::position_),
            column("orientation", &WallMotion::orientation_),
            column("linear_velocity", &WallMotion::linearVelocity_),
            column("angular_velocity", &WallMotion::angularVelocity_),
            column("linear_acceleration", &WallMotion::linearAcceleration_),
            column("angular_acceleration", &WallMotion::angularAcceleration_));

        constexpr auto k_wallBindingColumns = std::make_tuple(
            column("level_set_row", &SPHFastStartBinding::levelSetRow_),
            column("geometry_index", &SPHFastStartBinding::geometryIndex_),
            column("moving", &SPHFastStartBinding::moving_));

        constexpr auto k_fluidRowColumns = std::make_tuple(
            column("original_id", &SPHFastStartFluidRow::originalId_),
            column("position", &SPHFastStartFluidRow::position_),
            column("velocity", &SPHFastStartFluidRow::velocity_),
            column("displacement", &SPHFastStartFluidRow::displacement_),
            column("force", &SPHFastStartFluidRow::force_),
            column("force_prior", &SPHFastStartFluidRow::forcePrior_),
            column("gravity_force", &SPHFastStartFluidRow::gravityForce_),
            column("previous_gravity_force", &SPHFastStartFluidRow::previousGravityForce_),
            column("viscous_force", &SPHFastStartFluidRow::viscousForce_),
            column("previous_viscous_force", &SPHFastStartFluidRow::previousViscousForce_),
            column("mass", &SPHFastStartFluidRow::mass_),
            column("density", &SPHFastStartFluidRow::density_),
            column("pressure", &SPHFastStartFluidRow::pressure_),
            column("volume", &SPHFastStartFluidRow::volume_),
            column("reference_volume", &SPHFastStartFluidRow::referenceVolume_),
            column("compression", &SPHFastStartFluidRow::compression_),
            column("compression_rate", &SPHFastStartFluidRow::compressionRate_),
            column("linear_correction_matrix", &SPHFastStartFluidRow::linearCorrectionMatrix_));

        constexpr auto k_capillaryFluidRowColumns = std::tuple_cat(k_fluidRowColumns, std::make_tuple(
            column("previous_surface_tension_force", &SPHFastStartFluidRow::previousSurfaceTensionForce_)));

        constexpr auto k_wallRowColumns = std::make_tuple(
            column("position", &SPHFastStartWallRow::position_),
            column("normal", &SPHFastStartWallRow::normal_),
            column("velocity", &SPHFastStartWallRow::velocity_),
            column("acceleration", &SPHFastStartWallRow::acceleration_),
            column("force", &SPHFastStartWallRow::force_),
            column("force_prior", &SPHFastStartWallRow::forcePrior_),
            column("pressure_force", &SPHFastStartWallRow::pressureForce_),
            column("previous_pressure_force", &SPHFastStartWallRow::previousPressureForce_),
            column("viscous_force", &SPHFastStartWallRow::viscousForce_),
            column("previous_viscous_force", &SPHFastStartWallRow::previousViscousForce_));

        constexpr auto k_fluidStateColumns = std::make_tuple(
            column("original_id", &FluidState::originalId_),
            column("position", &FluidState::position_),
            column("velocity", &FluidState::velocity_),
            column("density", &FluidState::density_),
            column("pressure", &FluidState::pressure_));

        constexpr auto k_jetFluidStateColumns = std::tuple_cat(k_fluidStateColumns, std::make_tuple(
            column("jet_index", &FluidState::jetIndex_),
            column("is_jet_inlet", &FluidState::isJetInlet_)));

        constexpr auto k_wallLoadColumns = std::make_tuple(
            column("force", &WallLoad::force_),
            column("torque", &WallLoad::torque_),
            column("torque_center", &WallLoad::torqueCenter_),
            column("sample_time", &WallLoad::sampleTime_),
            column("wall_motion_time", &WallLoad::wallMotionTime_));

        /// Borrows the group whose typed columns follow.
        Group openGroup(hid_t group, const char* name)
        {
            return Group{H5Gopen2(group, name, H5P_DEFAULT)};
        }

        /// Number of scalar entries in one row of a supported field type.
        template <class t_value>
        constexpr hsize_t componentCount()
        {
            if constexpr (std::is_same_v<t_value, Vec3>) { return 3; }
            if constexpr (std::is_same_v<t_value, Quaternion>) { return 4; }
            if constexpr (std::is_same_v<t_value, Mat3>) { return 9; }
            return 1;
        }

        /// Reconstructs a scalar or tensor from one validated row of packed scalars.
        template <class t_value, class t_scalar>
        t_value unpackValue(const char* name, const t_scalar* storage)
        {
            if constexpr (std::is_same_v<t_value, Vec3>)
            {
                return {storage[0], storage[1], storage[2]};
            }
            else if constexpr (std::is_same_v<t_value, Quaternion>)
            {
                return {storage[0], storage[1], storage[2], storage[3]};
            }
            else if constexpr (std::is_same_v<t_value, Mat3>)
            {
                Mat3 value;
                std::copy_n(storage, 9, value.data());
                return value;
            }
            else if constexpr (std::is_same_v<t_value, bool>)
            {
                if (*storage == 0 || *storage == 1)
                {
                    return *storage != 0;
                }
            }
            else if constexpr (std::is_same_v<t_value, std::size_t>)
            {
                if (*storage >= 0 && static_cast<std::uint64_t>(*storage) <= std::numeric_limits<std::size_t>::max())
                {
                    return static_cast<std::size_t>(*storage);
                }
            }
            else if constexpr (std::is_same_v<t_value, int>)
            {
                if (*storage >= std::numeric_limits<int>::min() && *storage <= std::numeric_limits<int>::max())
                {
                    return static_cast<int>(*storage);
                }
            }
            else if constexpr (std::is_same_v<t_value, KernelCorrection>)
            {
                if (*storage == static_cast<std::int64_t>(KernelCorrection::None) ||
                    *storage == static_cast<std::int64_t>(KernelCorrection::Linear))
                {
                    return static_cast<KernelCorrection>(*storage);
                }
            }
            else
            {
                static_assert(std::is_same_v<t_value, Real>);
                return *storage;
            }
            throw std::invalid_argument(std::string("Invalid value in SPH fast-start field ") + name);
        }

        /// Reads and validates a complete typed dataset before passing its rows to the destination.
        template <class t_value, class t_assign>
        void readValues(t_assign assign, hid_t group, const char* name, std::optional<std::size_t> expectedRows)
        {
            constexpr bool k_integer = std::is_integral_v<t_value> || std::is_enum_v<t_value>;
            constexpr hsize_t k_components = componentCount<t_value>();
            using Scalar = std::conditional_t<k_integer, std::int64_t, double>;
            const Dataset dataset{H5Dopen2(group, name, H5P_DEFAULT)};
            const DataSpace space{H5Dget_space(dataset.id())};
            const DataType type{H5Dget_type(dataset.id())};
            const hid_t storedType = k_integer ? H5T_STD_I64LE : H5T_IEEE_F64LE;
            hsize_t dimensions[2]{};
            if (H5Sget_simple_extent_ndims(space.id()) != (k_components == 1 ? 1 : 2) ||
                H5Sget_simple_extent_dims(space.id(), dimensions, nullptr) < 0 ||
                H5Tequal(type.id(), storedType) <= 0 ||
                (k_components != 1 && dimensions[1] != k_components) ||
                dimensions[0] > std::numeric_limits<std::size_t>::max() / k_components ||
                (expectedRows && dimensions[0] != *expectedRows))
            {
                throw std::invalid_argument(std::string("Invalid SPH fast-start dataset ") + name);
            }
            const auto count = static_cast<std::size_t>(dimensions[0]);
            std::vector<Scalar> values(count * k_components);
            const hid_t memoryType = k_integer ? H5T_NATIVE_INT64 : H5T_NATIVE_DOUBLE;
            if (count != 0)
            {
                checkWrite(H5Dread(dataset.id(), memoryType, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()), name);
            }
            assign(count, [&](std::size_t row)
            {
                return unpackValue<t_value>(name, values.data() + row * k_components);
            });
        }

        /// Stores one checked-layout column with a single row.
        template <class t_value>
        void writeValue(hid_t group, const char* name, const t_value& value)
        {
            writeColumn(group, name, 1, [&](std::size_t) { return value; });
        }

        /// Reads the sole value of a scalar, vector, or tensor field.
        template <class t_value>
        t_value readValue(hid_t group, const char* name)
        {
            t_value value{};
            readValues<t_value>([&](std::size_t, const auto& at) { value = at(0); }, group, name, 1);
            return value;
        }

        /// Writes a standalone vector as one field.
        template <class t_value>
        void writeVector(hid_t group, const char* name, const std::vector<t_value>& values)
        {
            writeColumn(group, name, values.size(), [&](std::size_t i) { return values[i]; });
        }

        /// Reads a standalone vector from its dataset extent.
        template <class t_value>
        void readVector(std::vector<t_value>& values, hid_t group, const char* name)
        {
            readValues<t_value>([&](std::size_t count, const auto& at)
            {
                values.resize(count);
                for (std::size_t i = 0; i < count; ++i)
                {
                    values[i] = at(i);
                }
            }, group, name, std::nullopt);
        }

        /// Writes columns with an equal extent, preserving the supplied native row order.
        template <class t_record, class t_columns>
        void writeTable(hid_t parent, const char* name, const std::vector<t_record>& rows, const t_columns& columns)
        {
            const auto group = createGroup(parent, name);
            std::apply([&](const auto&... field)
            {
                (writeColumn(group.id(), field.name_, rows.size(),
                             [&](std::size_t i) { return rows[i].*(field.member_); }), ...);
            }, columns);
        }

        /// Reads one table column, adopting its extent only for the first field.
        template <class t_record, class t_value>
        void readField(std::vector<t_record>& rows, std::optional<std::size_t>& rowCount,
                       const Column<t_record, t_value>& field, hid_t group)
        {
            readValues<t_value>([&](std::size_t count, const auto& at)
            {
                if (!rowCount)
                {
                    rows.resize(count);
                    rowCount = count;
                }
                for (std::size_t i = 0; i < count; ++i)
                {
                    rows[i].*(field.member_) = at(i);
                }
            }, group, field.name_, rowCount);
        }

        /// Reads columns with a common extent into native-order rows.
        template <class t_record, class t_columns>
        void readTable(std::vector<t_record>& rows, hid_t parent, const char* name, const t_columns& columns)
        {
            const auto group = openGroup(parent, name);
            std::optional<std::size_t> rowCount;
            std::apply([&](const auto&... field)
            {
                (readField(rows, rowCount, field, group.id()), ...);
            }, columns);
        }

        /// Keep the legacy material layout when both surface tension coefficients are zero.
        void writeProperties(hid_t parent, const char* name, const FluidProperties& properties,
                             bool includeSurfaceTension)
        {
            const auto group = createGroup(parent, name);
            std::apply([&](const auto&... field)
            {
                (writeValue(group.id(), field.name_, properties.*(field.member_)), ...);
            }, k_propertiesColumns);
            if (includeSurfaceTension)
            {
                writeValue(group.id(), "surface_tension", properties.surfaceTension_);
            }
        }

        /// Older files omit the coefficient in both material groups.
        void readProperties(FluidProperties& properties, hid_t parent, const char* name, bool hasSurfaceTension)
        {
            const auto group = openGroup(parent, name);
            std::apply([&](const auto&... field)
            {
                ((properties.*(field.member_) = readValue<Real>(group.id(), field.name_)), ...);
            }, k_propertiesColumns);
            properties.surfaceTension_ = hasSurfaceTension ? readValue<Real>(group.id(), "surface_tension") : 0;
        }

        /// Writes one directional relation in ordered CSR form.
        void writeRelation(hid_t parent, const char* name, const SPHFastStartRelation& relation)
        {
            const auto group = createGroup(parent, name);
            writeVector(group.id(), "offsets", relation.offsets_);
            writeVector(group.id(), "neighbors", relation.neighbors_);
        }

        /// Reads ordered CSR data for validation against the source and target counts.
        void readRelation(SPHFastStartRelation& relation, hid_t parent, const char* name)
        {
            const auto group = openGroup(parent, name);
            readVector(relation.offsets_, group.id(), "offsets");
            readVector(relation.neighbors_, group.id(), "neighbors");
        }

        /// Writes one native wall population and its relations in both directions.
        void writeWallGroup(hid_t parent, const char* name, const SPHFastStartWallGroup& walls)
        {
            const auto group = createGroup(parent, name);
            writeTable(group.id(), "particles", walls.rows_, k_wallRowColumns);
            writeRelation(group.id(), "fluid_to_wall", walls.fluidToWall_);
            writeRelation(group.id(), "wall_to_fluid", walls.wallToFluid_);
        }

        /// Reads the wall fields and the two ordered native relations.
        void readWallGroup(SPHFastStartWallGroup& walls, hid_t parent, const char* name)
        {
            const auto group = openGroup(parent, name);
            readTable(walls.rows_, group.id(), "particles", k_wallRowColumns);
            readRelation(walls.fluidToWall_, group.id(), "fluid_to_wall");
            readRelation(walls.wallToFluid_, group.id(), "wall_to_fluid");
        }

        /// Writes clocks, held results and native arrays in a single checkpoint group.
        void writeBackend(hid_t group, const SPHBackendFastStartData& data)
        {
            const auto config = createGroup(group, "config");
            writeValue(config.id(), "domain_minimum", data.config_.domainMinimum_);
            writeValue(config.id(), "domain_maximum", data.config_.domainMaximum_);
            writeValue(config.id(), "reference_velocity", data.config_.referenceVelocity_);
            writeValue(config.id(), "kernel_correction", data.config_.kernelCorrection_);
            const bool includeSurfaceTension = data.config_.defaultProperties_.surfaceTension_ != 0 ||
                                               data.properties_.surfaceTension_ != 0;
            writeProperties(config.id(), "default_properties", data.config_.defaultProperties_, includeSurfaceTension);
            writeProperties(config.id(), "material_properties", data.properties_, includeSurfaceTension);
            writeValue(config.id(), "gravity", data.gravity_);

            if (!data.jets_.empty())
            {
                writeTable(config.id(), "jets", data.jets_, k_jetColumns);
            }

            writeTable(group, "wall_samples", data.wallSamples_, k_wallSampleColumns);
            writeTable(group, "initial_wall_motions", data.initialWallMotions_, k_wallMotionColumns);
            if (data.properties_.surfaceTension_ > 0)
            {
                writeTable(group, "native_fluid", data.fluid_, k_capillaryFluidRowColumns);
            }
            else
            {
                writeTable(group, "native_fluid", data.fluid_, k_fluidRowColumns);
            }
            writeWallGroup(group, "fixed_wall", data.fixedWall_);
            writeWallGroup(group, "moving_wall", data.movingWall_);
            writeRelation(group, "inner_relation", data.innerRelation_);

            const auto published = createGroup(group, "published");
            writeValue(published.id(), "dem_endpoint_time", data.published_.DEMEndpointTime_);
            writeValue(published.id(), "accepted_time", data.published_.acceptedTime_);
            writeValue(published.id(), "position_commit_time", data.published_.positionCommitTime_);
            if (data.jets_.empty())
            {
                writeTable(published.id(), "fluid", data.published_.fluid_, k_fluidStateColumns);
            }
            else
            {
                writeTable(published.id(), "fluid", data.published_.fluid_, k_jetFluidStateColumns);
            }
            writeTable(published.id(), "wall_loads", data.published_.wallLoads_, k_wallLoadColumns);
            writeValue(group, "native_time", data.nativeTime_);
            writeValue(group, "advection_time_step", data.advectionTimeStep_);
            writeValue(group, "advection_elapsed", data.advectionElapsed_);
            writeValue(group, "advection_step_index", data.advectionStepIndex_);
            writeValue(group, "has_pending_step", data.pending_.has_value());
            if (data.pending_)
            {
                const auto pending = createGroup(group, "pending_step");
                writeValue(pending.id(), "start_time", data.pending_->startTime_);
                writeValue(pending.id(), "end_time", data.pending_->endTime_);
                writeValue(pending.id(), "time_step", data.pending_->dt_);
                writeVector(pending.id(), "owner_torque_centers", data.pending_->ownerTorqueCenters_);
            }
        }

        /// Decodes native data without initializing or changing the SPH backend.
        void readBackend(SPHBackendFastStartData& data, hid_t group)
        {
            const auto config = openGroup(group, "config");
            data.config_.domainMinimum_ = readValue<Vec3>(config.id(), "domain_minimum");
            data.config_.domainMaximum_ = readValue<Vec3>(config.id(), "domain_maximum");
            data.config_.referenceVelocity_ = readValue<Real>(config.id(), "reference_velocity");
            data.config_.kernelCorrection_ = readValue<KernelCorrection>(config.id(), "kernel_correction");
            const htri_t hasCoefficient = H5Lexists(config.id(), "material_properties/surface_tension", H5P_DEFAULT);
            if (hasCoefficient < 0 ||
                H5Lexists(config.id(), "default_properties/surface_tension", H5P_DEFAULT) != hasCoefficient)
            {
                throw std::invalid_argument("Incomplete SPH surface tension properties.");
            }
            readProperties(data.config_.defaultProperties_, config.id(), "default_properties", hasCoefficient);
            readProperties(data.properties_, config.id(), "material_properties", hasCoefficient);
            data.gravity_ = readValue<Vec3>(config.id(), "gravity");

            readTable(data.wallSamples_, group, "wall_samples", k_wallSampleColumns);
            readTable(data.initialWallMotions_, group, "initial_wall_motions", k_wallMotionColumns);
            const htri_t hasHistory = H5Lexists(group, "native_fluid/previous_surface_tension_force", H5P_DEFAULT);
            if (hasHistory < 0 || (hasHistory > 0) != (data.properties_.surfaceTension_ > 0))
            {
                throw std::invalid_argument("SPH surface tension history does not match the fluid material.");
            }
            data.fluid_.clear();
            if (hasHistory)
            {
                readTable(data.fluid_, group, "native_fluid", k_capillaryFluidRowColumns);
            }
            else
            {
                readTable(data.fluid_, group, "native_fluid", k_fluidRowColumns);
            }
            readWallGroup(data.fixedWall_, group, "fixed_wall");
            readWallGroup(data.movingWall_, group, "moving_wall");
            readRelation(data.innerRelation_, group, "inner_relation");

            const auto published = openGroup(group, "published");
            data.published_.DEMEndpointTime_ = readValue<Real>(published.id(), "dem_endpoint_time");
            data.published_.acceptedTime_ = readValue<Real>(published.id(), "accepted_time");
            data.published_.positionCommitTime_ = readValue<Real>(published.id(), "position_commit_time");
            // Legacy checkpoints have neither nozzle definitions nor source columns.
            const htri_t hasJets = H5Lexists(config.id(), "jets", H5P_DEFAULT);
            if (hasJets < 0 || H5Lexists(published.id(), "fluid/jet_index", H5P_DEFAULT) != hasJets ||
                H5Lexists(published.id(), "fluid/is_jet_inlet", H5P_DEFAULT) != hasJets)
            {
                throw std::invalid_argument("Incomplete SPH jet checkpoint.");
            }
            data.published_.fluid_.clear();
            if (hasJets)
            {
                readTable(data.jets_, config.id(), "jets", k_jetColumns);
                if (data.jets_.empty())
                {
                    throw std::invalid_argument("An SPH jet checkpoint must include at least one nozzle.");
                }
                readTable(data.published_.fluid_, published.id(), "fluid", k_jetFluidStateColumns);
            }
            else
            {
                data.jets_.clear();
                readTable(data.published_.fluid_, published.id(), "fluid", k_fluidStateColumns);
            }
            data.published_.jetCount_ = data.jets_.size();
            readTable(data.published_.wallLoads_, published.id(), "wall_loads", k_wallLoadColumns);
            data.nativeTime_ = readValue<Real>(group, "native_time");
            data.advectionTimeStep_ = readValue<Real>(group, "advection_time_step");
            data.advectionElapsed_ = readValue<Real>(group, "advection_elapsed");
            data.advectionStepIndex_ = readValue<std::size_t>(group, "advection_step_index");
            if (readValue<bool>(group, "has_pending_step"))
            {
                const auto pending = openGroup(group, "pending_step");
                auto& step = data.pending_.emplace();
                step.startTime_ = readValue<Real>(pending.id(), "start_time");
                step.endTime_ = readValue<Real>(pending.id(), "end_time");
                step.dt_ = readValue<Real>(pending.id(), "time_step");
                readVector(step.ownerTorqueCenters_, pending.id(), "owner_torque_centers");
            }
        }
    } // namespace

    void readSPHFastStart(SPHFastStartData& data, const FastStartFile& file)
    {
        const auto group = openGroup(file.id(), "SPH");
        const auto native = openGroup(group.id(), "native");
        readBackend(data.backend_, native.id());
        readTable(data.wallBindings_, group.id(), "wall_bindings", k_wallBindingColumns);
        readTable(data.previousWallMotions_, group.id(), "previous_wall_motions", k_wallMotionColumns);
        data.previousDEMTime_ = readValue<Real>(group.id(), "previous_dem_time");
        if (readValue<bool>(group.id(), "has_wall_spacing"))
        {
            data.wallSpacing_ = readValue<Real>(group.id(), "wall_spacing");
        }
        data.wallLatticeOrigin_ = readValue<Vec3>(group.id(), "wall_lattice_origin");
        data.wallLoadOutputEnabled_ = readValue<bool>(group.id(), "wall_load_output_enabled");
        data.cpuThreadCount_ = readValue<int>(group.id(), "cpu_thread_count");
    }

    void writeSPHFastStart(const FastStartFile& file, const SPHFastStartData& data)
    {
        const auto group = createGroup(file.id(), "SPH");
        const auto native = createGroup(group.id(), "native");
        writeBackend(native.id(), data.backend_);
        writeTable(group.id(), "wall_bindings", data.wallBindings_, k_wallBindingColumns);
        writeTable(group.id(), "previous_wall_motions", data.previousWallMotions_, k_wallMotionColumns);
        writeValue(group.id(), "previous_dem_time", data.previousDEMTime_);
        writeValue(group.id(), "has_wall_spacing", data.wallSpacing_.has_value());
        if (data.wallSpacing_)
        {
            writeValue(group.id(), "wall_spacing", *data.wallSpacing_);
        }
        writeValue(group.id(), "wall_lattice_origin", data.wallLatticeOrigin_);
        writeValue(group.id(), "wall_load_output_enabled", data.wallLoadOutputEnabled_);
        writeValue(group.id(), "cpu_thread_count", data.cpuThreadCount_);
    }
} // namespace fundem
