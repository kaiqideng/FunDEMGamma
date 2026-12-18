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
            const char* name;
            t_value t_record::* member;
        };

        /// Pairs a stored dataset name with a record member.
        template <class t_record, class t_value>
        constexpr auto column(const char* name, t_value t_record::* member)
        {
            return Column<t_record, t_value>{name, member};
        }

        constexpr auto k_propertiesColumns = std::make_tuple(
            column("spacing", &FluidProperties::spacing),
            column("smoothing_length", &FluidProperties::smoothingLength),
            column("reference_density", &FluidProperties::referenceDensity),
            column("sound_speed", &FluidProperties::soundSpeed),
            column("dynamic_viscosity", &FluidProperties::dynamicViscosity));

        constexpr auto k_jetColumns = std::make_tuple(
            column("outlet_center", &FluidJet::outletCenter),
            column("direction", &FluidJet::direction),
            column("radius", &FluidJet::radius),
            column("speed", &FluidJet::speed),
            column("start_time", &FluidJet::startTime),
            column("duration", &FluidJet::duration));

        constexpr auto k_wallSampleColumns = std::make_tuple(
            column("owner_index", &WallSample::ownerIndex),
            column("local_position", &WallSample::localPosition),
            column("local_normal", &WallSample::localNormal),
            column("volume", &WallSample::volume),
            column("moving", &WallSample::moving));

        constexpr auto k_wallMotionColumns = std::make_tuple(
            column("position", &WallMotion::position),
            column("orientation", &WallMotion::orientation),
            column("linear_velocity", &WallMotion::linearVelocity),
            column("angular_velocity", &WallMotion::angularVelocity),
            column("linear_acceleration", &WallMotion::linearAcceleration),
            column("angular_acceleration", &WallMotion::angularAcceleration));

        constexpr auto k_wallBindingColumns = std::make_tuple(
            column("level_set_row", &SPHFastStartBinding::levelSetRow),
            column("geometry_index", &SPHFastStartBinding::geometryIndex),
            column("moving", &SPHFastStartBinding::moving));

        constexpr auto k_fluidRowColumns = std::make_tuple(
            column("original_id", &SPHFastStartFluidRow::originalId),
            column("position", &SPHFastStartFluidRow::position),
            column("velocity", &SPHFastStartFluidRow::velocity),
            column("displacement", &SPHFastStartFluidRow::displacement),
            column("force", &SPHFastStartFluidRow::force),
            column("force_prior", &SPHFastStartFluidRow::forcePrior),
            column("gravity_force", &SPHFastStartFluidRow::gravityForce),
            column("previous_gravity_force", &SPHFastStartFluidRow::previousGravityForce),
            column("viscous_force", &SPHFastStartFluidRow::viscousForce),
            column("previous_viscous_force", &SPHFastStartFluidRow::previousViscousForce),
            column("mass", &SPHFastStartFluidRow::mass),
            column("density", &SPHFastStartFluidRow::density),
            column("pressure", &SPHFastStartFluidRow::pressure),
            column("volume", &SPHFastStartFluidRow::volume),
            column("reference_volume", &SPHFastStartFluidRow::referenceVolume),
            column("compression", &SPHFastStartFluidRow::compression),
            column("compression_rate", &SPHFastStartFluidRow::compressionRate),
            column("linear_correction_matrix", &SPHFastStartFluidRow::linearCorrectionMatrix));

        constexpr auto k_capillaryFluidRowColumns = std::tuple_cat(k_fluidRowColumns, std::make_tuple(
            column("previous_surface_tension_force", &SPHFastStartFluidRow::previousSurfaceTensionForce)));

        constexpr auto k_wallRowColumns = std::make_tuple(
            column("position", &SPHFastStartWallRow::position),
            column("normal", &SPHFastStartWallRow::normal),
            column("velocity", &SPHFastStartWallRow::velocity),
            column("acceleration", &SPHFastStartWallRow::acceleration),
            column("force", &SPHFastStartWallRow::force),
            column("force_prior", &SPHFastStartWallRow::forcePrior),
            column("pressure_force", &SPHFastStartWallRow::pressureForce),
            column("previous_pressure_force", &SPHFastStartWallRow::previousPressureForce),
            column("viscous_force", &SPHFastStartWallRow::viscousForce),
            column("previous_viscous_force", &SPHFastStartWallRow::previousViscousForce));

        constexpr auto k_fluidStateColumns = std::make_tuple(
            column("original_id", &FluidState::originalId),
            column("position", &FluidState::position),
            column("velocity", &FluidState::velocity),
            column("density", &FluidState::density),
            column("pressure", &FluidState::pressure));

        constexpr auto k_jetFluidStateColumns = std::tuple_cat(k_fluidStateColumns, std::make_tuple(
            column("jet_index", &FluidState::jetIndex),
            column("is_jet_inlet", &FluidState::isJetInlet)));

        constexpr auto k_wallLoadColumns = std::make_tuple(
            column("force", &WallLoad::force),
            column("torque", &WallLoad::torque),
            column("torque_center", &WallLoad::torqueCenter),
            column("sample_time", &WallLoad::sampleTime),
            column("wall_motion_time", &WallLoad::wallMotionTime));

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
                (writeColumn(group.id(), field.name, rows.size(),
                             [&](std::size_t i) { return rows[i].*(field.member); }), ...);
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
                    rows[i].*(field.member) = at(i);
                }
            }, group, field.name, rowCount);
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
                (writeValue(group.id(), field.name, properties.*(field.member)), ...);
            }, k_propertiesColumns);
            if (includeSurfaceTension)
            {
                writeValue(group.id(), "surface_tension", properties.surfaceTension);
            }
        }

        /// Older files omit the coefficient in both material groups.
        void readProperties(FluidProperties& properties, hid_t parent, const char* name, bool hasSurfaceTension)
        {
            const auto group = openGroup(parent, name);
            std::apply([&](const auto&... field)
            {
                ((properties.*(field.member) = readValue<Real>(group.id(), field.name)), ...);
            }, k_propertiesColumns);
            properties.surfaceTension = hasSurfaceTension ? readValue<Real>(group.id(), "surface_tension") : 0;
        }

        /// Writes one directional relation in ordered CSR form.
        void writeRelation(hid_t parent, const char* name, const SPHFastStartRelation& relation)
        {
            const auto group = createGroup(parent, name);
            writeVector(group.id(), "offsets", relation.offsets);
            writeVector(group.id(), "neighbors", relation.neighbors);
        }

        /// Reads ordered CSR data for validation against the source and target counts.
        void readRelation(SPHFastStartRelation& relation, hid_t parent, const char* name)
        {
            const auto group = openGroup(parent, name);
            readVector(relation.offsets, group.id(), "offsets");
            readVector(relation.neighbors, group.id(), "neighbors");
        }

        /// Writes one native wall population and its relations in both directions.
        void writeWallGroup(hid_t parent, const char* name, const SPHFastStartWallGroup& walls)
        {
            const auto group = createGroup(parent, name);
            writeTable(group.id(), "particles", walls.rows, k_wallRowColumns);
            writeRelation(group.id(), "fluid_to_wall", walls.fluidToWall);
            writeRelation(group.id(), "wall_to_fluid", walls.wallToFluid);
        }

        /// Reads the wall fields and the two ordered native relations.
        void readWallGroup(SPHFastStartWallGroup& walls, hid_t parent, const char* name)
        {
            const auto group = openGroup(parent, name);
            readTable(walls.rows, group.id(), "particles", k_wallRowColumns);
            readRelation(walls.fluidToWall, group.id(), "fluid_to_wall");
            readRelation(walls.wallToFluid, group.id(), "wall_to_fluid");
        }

        /// Writes clocks, held results and native arrays in a single checkpoint group.
        void writeBackend(hid_t group, const SPHBackendFastStartData& data)
        {
            const auto config = createGroup(group, "config");
            writeValue(config.id(), "domain_minimum", data.config.domainMinimum);
            writeValue(config.id(), "domain_maximum", data.config.domainMaximum);
            writeValue(config.id(), "reference_velocity", data.config.referenceVelocity);
            writeValue(config.id(), "kernel_correction", data.config.kernelCorrection);
            const bool includeSurfaceTension = data.config.defaultProperties.surfaceTension != 0 ||
                                               data.properties.surfaceTension != 0;
            writeProperties(config.id(), "default_properties", data.config.defaultProperties, includeSurfaceTension);
            writeProperties(config.id(), "material_properties", data.properties, includeSurfaceTension);
            writeValue(config.id(), "gravity", data.gravity);

            if (!data.jets.empty())
            {
                writeTable(config.id(), "jets", data.jets, k_jetColumns);
            }

            writeTable(group, "wall_samples", data.wallSamples, k_wallSampleColumns);
            writeTable(group, "initial_wall_motions", data.initialWallMotions, k_wallMotionColumns);
            if (data.properties.surfaceTension > 0)
            {
                writeTable(group, "native_fluid", data.fluid, k_capillaryFluidRowColumns);
            }
            else
            {
                writeTable(group, "native_fluid", data.fluid, k_fluidRowColumns);
            }
            writeWallGroup(group, "fixed_wall", data.fixedWall);
            writeWallGroup(group, "moving_wall", data.movingWall);
            writeRelation(group, "inner_relation", data.innerRelation);

            const auto published = createGroup(group, "published");
            writeValue(published.id(), "dem_endpoint_time", data.published.DEMEndpointTime);
            writeValue(published.id(), "accepted_time", data.published.acceptedTime);
            writeValue(published.id(), "position_commit_time", data.published.positionCommitTime);
            if (data.jets.empty())
            {
                writeTable(published.id(), "fluid", data.published.fluid, k_fluidStateColumns);
            }
            else
            {
                writeTable(published.id(), "fluid", data.published.fluid, k_jetFluidStateColumns);
            }
            writeTable(published.id(), "wall_loads", data.published.wallLoads, k_wallLoadColumns);
            writeValue(group, "native_time", data.nativeTime);
            writeValue(group, "advection_time_step", data.advectionTimeStep);
            writeValue(group, "advection_elapsed", data.advectionElapsed);
            writeValue(group, "advection_step_index", data.advectionStepIndex);
            writeValue(group, "has_pending_step", data.pending.has_value());
            if (data.pending)
            {
                const auto pending = createGroup(group, "pending_step");
                writeValue(pending.id(), "start_time", data.pending->startTime);
                writeValue(pending.id(), "end_time", data.pending->endTime);
                writeValue(pending.id(), "time_step", data.pending->dt);
                writeVector(pending.id(), "owner_torque_centers", data.pending->ownerTorqueCenters);
            }
        }

        /// Decodes native data without initializing or changing the SPH backend.
        void readBackend(SPHBackendFastStartData& data, hid_t group)
        {
            const auto config = openGroup(group, "config");
            data.config.domainMinimum = readValue<Vec3>(config.id(), "domain_minimum");
            data.config.domainMaximum = readValue<Vec3>(config.id(), "domain_maximum");
            data.config.referenceVelocity = readValue<Real>(config.id(), "reference_velocity");
            data.config.kernelCorrection = readValue<KernelCorrection>(config.id(), "kernel_correction");
            const htri_t hasCoefficient = H5Lexists(config.id(), "material_properties/surface_tension", H5P_DEFAULT);
            if (hasCoefficient < 0 ||
                H5Lexists(config.id(), "default_properties/surface_tension", H5P_DEFAULT) != hasCoefficient)
            {
                throw std::invalid_argument("Incomplete SPH surface tension properties.");
            }
            readProperties(data.config.defaultProperties, config.id(), "default_properties", hasCoefficient);
            readProperties(data.properties, config.id(), "material_properties", hasCoefficient);
            data.gravity = readValue<Vec3>(config.id(), "gravity");

            readTable(data.wallSamples, group, "wall_samples", k_wallSampleColumns);
            readTable(data.initialWallMotions, group, "initial_wall_motions", k_wallMotionColumns);
            const htri_t hasHistory = H5Lexists(group, "native_fluid/previous_surface_tension_force", H5P_DEFAULT);
            if (hasHistory < 0 || (hasHistory > 0) != (data.properties.surfaceTension > 0))
            {
                throw std::invalid_argument("SPH surface tension history does not match the fluid material.");
            }
            data.fluid.clear();
            if (hasHistory)
            {
                readTable(data.fluid, group, "native_fluid", k_capillaryFluidRowColumns);
            }
            else
            {
                readTable(data.fluid, group, "native_fluid", k_fluidRowColumns);
            }
            readWallGroup(data.fixedWall, group, "fixed_wall");
            readWallGroup(data.movingWall, group, "moving_wall");
            readRelation(data.innerRelation, group, "inner_relation");

            const auto published = openGroup(group, "published");
            data.published.DEMEndpointTime = readValue<Real>(published.id(), "dem_endpoint_time");
            data.published.acceptedTime = readValue<Real>(published.id(), "accepted_time");
            data.published.positionCommitTime = readValue<Real>(published.id(), "position_commit_time");
            // Legacy checkpoints have neither nozzle definitions nor source columns.
            const htri_t hasJets = H5Lexists(config.id(), "jets", H5P_DEFAULT);
            if (hasJets < 0 || H5Lexists(published.id(), "fluid/jet_index", H5P_DEFAULT) != hasJets ||
                H5Lexists(published.id(), "fluid/is_jet_inlet", H5P_DEFAULT) != hasJets)
            {
                throw std::invalid_argument("Incomplete SPH jet checkpoint.");
            }
            data.published.fluid.clear();
            if (hasJets)
            {
                readTable(data.jets, config.id(), "jets", k_jetColumns);
                if (data.jets.empty())
                {
                    throw std::invalid_argument("An SPH jet checkpoint must include at least one nozzle.");
                }
                readTable(data.published.fluid, published.id(), "fluid", k_jetFluidStateColumns);
            }
            else
            {
                data.jets.clear();
                readTable(data.published.fluid, published.id(), "fluid", k_fluidStateColumns);
            }
            data.published.jetCount = data.jets.size();
            readTable(data.published.wallLoads, published.id(), "wall_loads", k_wallLoadColumns);
            data.nativeTime = readValue<Real>(group, "native_time");
            data.advectionTimeStep = readValue<Real>(group, "advection_time_step");
            data.advectionElapsed = readValue<Real>(group, "advection_elapsed");
            data.advectionStepIndex = readValue<std::size_t>(group, "advection_step_index");
            if (readValue<bool>(group, "has_pending_step"))
            {
                const auto pending = openGroup(group, "pending_step");
                auto& step = data.pending.emplace();
                step.startTime = readValue<Real>(pending.id(), "start_time");
                step.endTime = readValue<Real>(pending.id(), "end_time");
                step.dt = readValue<Real>(pending.id(), "time_step");
                readVector(step.ownerTorqueCenters, pending.id(), "owner_torque_centers");
            }
        }
    } // namespace

    void readSPHFastStart(SPHFastStartData& data, const FastStartFile& file)
    {
        const auto group = openGroup(file.id(), "SPH");
        const auto native = openGroup(group.id(), "native");
        readBackend(data.backend, native.id());
        readTable(data.wallBindings, group.id(), "wall_bindings", k_wallBindingColumns);
        readTable(data.previousWallMotions, group.id(), "previous_wall_motions", k_wallMotionColumns);
        data.previousDEMTime = readValue<Real>(group.id(), "previous_dem_time");
        if (readValue<bool>(group.id(), "has_wall_spacing"))
        {
            data.wallSpacing = readValue<Real>(group.id(), "wall_spacing");
        }
        data.wallLatticeOrigin = readValue<Vec3>(group.id(), "wall_lattice_origin");
        data.wallLoadOutputEnabled = readValue<bool>(group.id(), "wall_load_output_enabled");
        data.cpuThreadCount = readValue<int>(group.id(), "cpu_thread_count");
    }

    void writeSPHFastStart(const FastStartFile& file, const SPHFastStartData& data)
    {
        const auto group = createGroup(file.id(), "SPH");
        const auto native = createGroup(group.id(), "native");
        writeBackend(native.id(), data.backend);
        writeTable(group.id(), "wall_bindings", data.wallBindings, k_wallBindingColumns);
        writeTable(group.id(), "previous_wall_motions", data.previousWallMotions, k_wallMotionColumns);
        writeValue(group.id(), "previous_dem_time", data.previousDEMTime);
        writeValue(group.id(), "has_wall_spacing", data.wallSpacing.has_value());
        if (data.wallSpacing)
        {
            writeValue(group.id(), "wall_spacing", *data.wallSpacing);
        }
        writeValue(group.id(), "wall_lattice_origin", data.wallLatticeOrigin);
        writeValue(group.id(), "wall_load_output_enabled", data.wallLoadOutputEnabled);
        writeValue(group.id(), "cpu_thread_count", data.cpuThreadCount);
    }
} // namespace fundem
