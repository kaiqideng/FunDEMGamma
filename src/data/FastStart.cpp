/// @file FastStart.cpp
#include "data/FastStart.h"

#include "data/Hdf5IO.h"
#include "geometry/types/LevelSetVerletEnvelope.h"
#include "math/Indexing.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>

namespace fundem
{
    namespace
    {
        using namespace outputDetail;
        constexpr std::int64_t k_contactTableVersion = 2;
        constexpr std::int64_t k_fastStartVersion = 3;
        constexpr std::size_t k_checkpointIDLength = 32;
        constexpr std::size_t k_maxExtensionKindLength = 64;
        constexpr std::size_t k_maxExtensionNameLength =
            k_maxExtensionKindLength + k_checkpointIDLength + sizeof("restart...fstart") - 1;

        template <class t_member>
        auto column(const char* name, t_member member)
        {
            return std::pair{name, member};
        }

        auto fields(const ParticleMaterial*)
        {
            return std::make_tuple(
                column("density", ParticleMaterial::DensityField::k_member),
                column("young_modulus", ParticleMaterial::YoungModulusField::k_member),
                column("poisson_ratio", ParticleMaterial::PoissonRatioField::k_member));
        }

        auto fields(const BondMaterial*)
        {
            return std::make_tuple(
                column("young_modulus", BondMaterial::YoungModulusField::k_member),
                column("poisson_ratio", BondMaterial::PoissonRatioField::k_member),
                column("cohesion", BondMaterial::CohesionField::k_member),
                column("tensile_strength", BondMaterial::TensileStrengthField::k_member),
                column("internal_friction_coefficient", BondMaterial::InternalFrictionCoefficientField::k_member),
                column("mode_i_critical_energy", BondMaterial::ModeICriticalEnergyField::k_member),
                column("mode_ii_critical_energy", BondMaterial::ModeIICriticalEnergyField::k_member),
                column("mode_mixity_exponent", BondMaterial::ModeMixityExponentField::k_member),
                column("fracture_mode", BondMaterial::FractureModeField::k_member));
        }

        auto fields(const LinearContactMaterial*)
        {
            return std::make_tuple(
                column("first_particle_material_index", LinearContactMaterial::FirstParticleMaterialIndexField::k_member),
                column("second_particle_material_index", LinearContactMaterial::SecondParticleMaterialIndexField::k_member),
                column("normal_stiffness", LinearContactMaterial::NormalStiffnessField::k_member),
                column("sliding_stiffness", LinearContactMaterial::SlidingStiffnessField::k_member),
                column("rolling_stiffness", LinearContactMaterial::RollingStiffnessField::k_member),
                column("torsional_stiffness", LinearContactMaterial::TorsionalStiffnessField::k_member),
                column("normal_damping_coefficient", LinearContactMaterial::NormalDampingCoefficientField::k_member),
                column("sliding_damping_coefficient", LinearContactMaterial::SlidingDampingCoefficientField::k_member),
                column("rolling_damping_coefficient", LinearContactMaterial::RollingDampingCoefficientField::k_member),
                column("torsional_damping_coefficient", LinearContactMaterial::TorsionalDampingCoefficientField::k_member),
                column("sliding_friction_coefficient", LinearContactMaterial::SlidingFrictionCoefficientField::k_member),
                column("rolling_friction_coefficient", LinearContactMaterial::RollingFrictionCoefficientField::k_member),
                column("torsional_friction_coefficient", LinearContactMaterial::TorsionalFrictionCoefficientField::k_member),
                column("dissipation_coefficient", LinearContactMaterial::DissipationCoefficientField::k_member),
                column("stiffness_enabled", LinearContactMaterial::StiffnessEnabledField::k_member),
                column("dashpot_damping_enabled", LinearContactMaterial::DashpotDampingEnabledField::k_member));
        }

        auto fields(const LevelSetContactMaterial*)
        {
            return std::make_tuple(
                column("first_particle_material_index", LevelSetContactMaterial::FirstParticleMaterialIndexField::k_member),
                column("second_particle_material_index", LevelSetContactMaterial::SecondParticleMaterialIndexField::k_member),
                column("normal_stiffness_per_unit_area", LevelSetContactMaterial::NormalStiffnessPerUnitAreaField::k_member),
                column("tangential_stiffness_per_unit_area", LevelSetContactMaterial::TangentialStiffnessPerUnitAreaField::k_member),
                column("normal_damping_coefficient", LevelSetContactMaterial::NormalDampingCoefficientField::k_member),
                column("tangential_damping_coefficient", LevelSetContactMaterial::TangentialDampingCoefficientField::k_member),
                column("tangential_friction_coefficient", LevelSetContactMaterial::TangentialFrictionCoefficientField::k_member),
                column("dissipation_coefficient", LevelSetContactMaterial::DissipationCoefficientField::k_member),
                column("dashpot_damping_enabled", LevelSetContactMaterial::DashpotDampingEnabledField::k_member));
        }

        auto fields(const Bond*)
        {
            return std::make_tuple(
                column("pair_type", Bond::PairTypeField::k_member),
                column("master_particle_index", Bond::MasterParticleIndexField::k_member),
                column("slave_particle_index", Bond::SlaveParticleIndexField::k_member),
                column("master_precedes_slave", Bond::MasterPrecedesSlaveField::k_member),
                column("bond_material_index", Bond::BondMaterialIndexField::k_member),
                column("reference_midpoint", Bond::ReferenceMidpointField::k_member),
                column("reference_normal", Bond::ReferenceNormalField::k_member),
                column("reference_length", Bond::ReferenceLengthField::k_member),
                column("cross_section_area", Bond::CrossSectionAreaField::k_member),
                column("master_endpoint_local_position", Bond::MasterEndpointLocalPositionField::k_member),
                column("master_endpoint_local_normal", Bond::MasterEndpointLocalNormalField::k_member),
                column("master_endpoint_local_tangent1", Bond::MasterEndpointLocalTangent1Field::k_member),
                column("master_endpoint_local_tangent2", Bond::MasterEndpointLocalTangent2Field::k_member),
                column("slave_endpoint_local_position", Bond::SlaveEndpointLocalPositionField::k_member),
                column("slave_endpoint_local_normal", Bond::SlaveEndpointLocalNormalField::k_member),
                column("slave_endpoint_local_tangent1", Bond::SlaveEndpointLocalTangent1Field::k_member),
                column("slave_endpoint_local_tangent2", Bond::SlaveEndpointLocalTangent2Field::k_member),
                column("axial_stiffness", Bond::AxialStiffnessField::k_member),
                column("shear_stiffness", Bond::ShearStiffnessField::k_member),
                column("bending_stiffness", Bond::BendingStiffnessField::k_member),
                column("torsional_stiffness", Bond::TorsionalStiffnessField::k_member),
                column("point", Bond::PointField::k_member),
                column("normal", Bond::NormalField::k_member),
                column("force", Bond::ForceField::k_member),
                column("section_torque", Bond::SectionTorqueField::k_member),
                column("axial_elastic_energy", Bond::AxialElasticEnergyField::k_member),
                column("shear_elastic_energy", Bond::ShearElasticEnergyField::k_member),
                column("bending_elastic_energy", Bond::BendingElasticEnergyField::k_member),
                column("torsional_elastic_energy", Bond::TorsionalElasticEnergyField::k_member),
                column("damage_factor", Bond::DamageFactorField::k_member),
                column("damage_started", Bond::DamageStartedField::k_member),
                column("onset_effective_stress", Bond::OnsetEffectiveStressField::k_member),
                column("onset_effective_displacement", Bond::OnsetEffectiveDisplacementField::k_member),
                column("maximum_effective_displacement", Bond::MaximumEffectiveDisplacementField::k_member),
                column("failure_effective_displacement", Bond::FailureEffectiveDisplacementField::k_member),
                column("mixed_mode_critical_energy_release_rate", Bond::MixedModeCriticalEnergyReleaseRateField::k_member));
        }

        auto fields(const NeighborRange*)
        {
            return std::make_tuple(
                column("count", NeighborRange::CountField::k_member),
                column("end_offset", NeighborRange::EndOffsetField::k_member));
        }

        auto fields(const Contact*)
        {
            return std::make_tuple(
                column("master_particle_index", Contact::MasterParticleIndexField::k_member),
                column("slave_particle_index", Contact::SlaveParticleIndexField::k_member),
                column("force", Contact::ForceField::k_member),
                column("point", Contact::PointField::k_member),
                column("normal", Contact::NormalField::k_member),
                column("overlap", Contact::OverlapField::k_member),
                column("effective_mass", Contact::EffectiveMassField::k_member),
                column("normal_force_magnitude", Contact::NormalForceMagnitudeField::k_member),
                column("normal_elastic_energy", Contact::NormalElasticEnergyField::k_member));
        }

        auto fields(const SphereRelatedContact*)
        {
            using Row = SphereRelatedContact;
            return std::tuple_cat(fields(static_cast<const Contact*>(nullptr)), std::make_tuple(
                column("torque", Row::TorqueField::k_member),
                column("effective_radius", Row::EffectiveRadiusField::k_member),
                column("sliding_elastic_energy", Row::SlidingElasticEnergyField::k_member),
                column("rolling_elastic_energy", Row::RollingElasticEnergyField::k_member),
                column("torsional_elastic_energy", Row::TorsionalElasticEnergyField::k_member),
                column("sliding_spring_deformation", Row::SlidingSpringDeformationField::k_member),
                column("rolling_spring_deformation", Row::RollingSpringDeformationField::k_member),
                column("torsional_spring_deformation", Row::TorsionalSpringDeformationField::k_member)));
        }

        auto fields(const LevelSetContact*)
        {
            using Row = LevelSetContact;
            return std::tuple_cat(fields(static_cast<const Contact*>(nullptr)), std::make_tuple(
                column("global_surface_node_index", Row::GlobalSurfaceNodeIndexField::k_member),
                column("area", Row::AreaField::k_member),
                column("tangential_elastic_energy", Row::TangentialElasticEnergyField::k_member),
                column("tangential_spring_deformation", Row::TangentialSpringDeformationField::k_member)));
        }

        auto fields(const SurfaceNode*)
        {
            return std::make_tuple(
                column("local_position", SurfaceNode::LocalPositionField::k_member),
                column("area", SurfaceNode::AreaField::k_member));
        }

        auto fields(const SurfaceTriangle*)
        {
            return std::make_tuple(
                column("node_indices", SurfaceTriangle::NodeIndicesField::k_member));
        }

        auto fields(const RigidBody*)
        {
            return std::make_tuple(
                column("position", RigidBody::PositionField::k_member),
                column("orientation", RigidBody::OrientationField::k_member),
                column("velocity", RigidBody::VelocityField::k_member),
                column("angular_velocity", RigidBody::AngularVelocityField::k_member),
                column("force", RigidBody::ForceField::k_member),
                column("torque", RigidBody::TorqueField::k_member),
                column("inverse_mass", RigidBody::InverseMassField::k_member),
                column("inertia_tensor", RigidBody::InertiaTensorField::k_member),
                column("inverse_inertia_tensor", RigidBody::InverseInertiaTensorField::k_member));
        }

        auto fields(const Sphere*)
        {
            return std::tuple_cat(fields(static_cast<const RigidBody*>(nullptr)), std::make_tuple(
                column("particle_material_index", Sphere::ParticleMaterialIndexField::k_member),
                column("radius", Sphere::RadiusField::k_member)));
        }

        auto fields(const LevelSetParticle*)
        {
            return std::tuple_cat(fields(static_cast<const RigidBody*>(nullptr)), std::make_tuple(
                column("particle_material_index", LevelSetParticle::ParticleMaterialIndexField::k_member),
                column("geometry_index", LevelSetParticle::GeometryIndexField::k_member)));
        }

        template <class t_scalar>
        t_scalar readScalar(hid_t group, const char* name)
        {
            const Attribute attribute{H5Aopen(group, name, H5P_DEFAULT)};
            const DataSpace space{H5Aget_space(attribute.id())};
            if (H5Sget_simple_extent_type(space.id()) != H5S_SCALAR)
            {
                throw std::invalid_argument(std::string("Fast-start attribute must be scalar: ") + name);
            }
            t_scalar value{};
            checkRead(H5Aread(attribute.id(), nativeType<t_scalar>(), &value), name);
            return value;
        }

        template <class t_scalar>
        void writeScalar(hid_t group, const char* name, t_scalar value)
        {
            const DataSpace scalar{H5Screate(H5S_SCALAR)};
            const hid_t type = std::is_same_v<t_scalar, double> ? H5T_IEEE_F64LE : H5T_STD_I64LE;
            writeAttribute(group, name, type, nativeType<t_scalar>(), &value, scalar.id());
        }

        std::size_t readCount(hid_t group, const char* name)
        {
            const auto value = readScalar<std::int64_t>(group, name);
            if (value < 0 || static_cast<std::uint64_t>(value) > std::numeric_limits<std::size_t>::max())
            {
                throw std::invalid_argument(std::string("Fast-start count is out of range: ") + name);
            }
            return static_cast<std::size_t>(value);
        }

        void writeCount(hid_t group, const char* name, std::size_t value)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            {
                throw std::overflow_error(std::string("Fast-start count is out of range: ") + name);
            }
            writeScalar(group, name, static_cast<std::int64_t>(value));
        }

        /// Reads a bounded fixed-size ASCII scalar containing archive metadata.
        std::string readTextAttribute(hid_t file, const char* name)
        {
            const Attribute attribute{H5Aopen(file, name, H5P_DEFAULT)};
            const DataSpace space{H5Aget_space(attribute.id())};
            const DataType type{H5Aget_type(attribute.id())};
            const auto length = H5Tget_size(type.id());
            if (H5Sget_simple_extent_type(space.id()) != H5S_SCALAR ||
                H5Tget_class(type.id()) != H5T_STRING || H5Tis_variable_str(type.id()) != 0 ||
                length == 0 || length > k_maxExtensionNameLength)
            {
                throw std::invalid_argument(std::string("Invalid fast-start text attribute: ") + name);
            }
            std::string value(length, '\0');
            checkRead(H5Aread(attribute.id(), type.id(), value.data()), name);
            return value;
        }

        /// Checks that a module identifier is safe within an archive basename.
        bool isExtensionKind(std::string_view kind)
        {
            return !kind.empty() && kind.size() <= k_maxExtensionKindLength &&
                   std::all_of(kind.begin(), kind.end(), [](char character)
                   {
                       return (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
                              (character >= '0' && character <= '9') || character == '-' || character == '_';
                   });
        }

        /// Checks that a generation identifier matches its canonical hexadecimal representation.
        bool isCheckpointID(std::string_view id)
        {
            return id.size() == k_checkpointIDLength &&
                   std::all_of(id.begin(), id.end(), [](char character)
                   {
                       return (character >= '0' && character <= '9') || (character >= 'a' && character <= 'f');
                   });
        }

        /// Generates an identifier for a new archive generation.
        std::string generateCheckpointID()
        {
            constexpr char k_hexDigits[] = "0123456789abcdef";
            std::random_device source;
            std::uniform_int_distribution<std::size_t> nextDigit(0, 15);
            std::string id(k_checkpointIDLength, '0');
            for (auto& character : id)
            {
                character = k_hexDigits[nextDigit(source)];
            }
            return id;
        }

        /// Forms the only permitted relative filename for a coupled archive's sidecar.
        std::filesystem::path extensionFileName(std::string_view kind, std::string_view checkpointID)
        {
            std::string fileName{"restart."};
            fileName.append(kind).append(".").append(checkpointID).append(".fstart");
            return fileName;
        }

        /// Opens a matching regular sibling sidecar and verifies its generation and DEM step.
        /// @param extensionPath Matched sidecar written only after its metadata has passed validation.
        /// @param mainPath Main archive path, used to resolve the sidecar sibling.
        /// @param mainFile Main HDF5 file containing the extension metadata.
        /// @param expectedKind Coupling kind required by the caller.
        /// @param demStep Main archive's last completed DEM step.
        File openFastStartExtension(
            std::filesystem::path& extensionPath,
            const std::filesystem::path& mainPath,
            hid_t mainFile,
            std::string_view expectedKind,
            std::size_t demStep)
        {
            const auto kind = readTextAttribute(mainFile, "extension_kind");
            const auto checkpointID = readTextAttribute(mainFile, "checkpoint_id");
            if (!isExtensionKind(kind) || (!expectedKind.empty() && kind != expectedKind) ||
                !isCheckpointID(checkpointID))
            {
                throw std::invalid_argument("Invalid fast-start extension kind or checkpoint identifier.");
            }

            const auto fileName = extensionFileName(kind, checkpointID);
            if (readTextAttribute(mainFile, "extension_file") != fileName.string())
            {
                throw std::invalid_argument("Invalid fast-start extension filename.");
            }

            auto sidecarPath = mainPath.parent_path() / fileName;
            if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(sidecarPath)))
            {
                throw std::invalid_argument("Fast-start extension must be a regular sibling file: " + sidecarPath.string());
            }

            File sidecar{H5Fopen(sidecarPath.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
            if (readTextAttribute(sidecar.id(), "extension_kind") != kind ||
                readTextAttribute(sidecar.id(), "checkpoint_id") != checkpointID ||
                readCount(sidecar.id(), "dem_step") != demStep)
            {
                throw std::invalid_argument("Fast-start extension belongs to a different checkpoint generation.");
            }
            extensionPath = std::move(sidecarPath);
            return sidecar;
        }

        /// Restores one member from its packed scalar representation.
        /// @tparam t_value Member type requested by the checkpoint layout.
        template <class t_value>
        t_value unpack(const ColumnScalar<t_value>* values)
        {
            if constexpr (std::is_same_v<t_value, Vec3>)
            {
                return {values[0], values[1], values[2]};
            }
            else if constexpr (std::is_same_v<t_value, Quaternion>)
            {
                return {values[0], values[1], values[2], values[3]};
            }
            else if constexpr (std::is_same_v<t_value, Mat3>)
            {
                return {values[0], values[1], values[2], values[3], values[4], values[5],
                        values[6], values[7], values[8]};
            }
            else if constexpr (k_isIndexTriple<t_value>)
            {
                return {unpack<int>(values), unpack<int>(values + 1), unpack<int>(values + 2)};
            }
            else if constexpr (std::is_enum_v<t_value>)
            {
                return static_cast<t_value>(unpack<std::underlying_type_t<t_value>>(values));
            }
            else
            {
                if constexpr (std::is_integral_v<t_value>)
                {
                    if (*values < static_cast<std::int64_t>(std::numeric_limits<t_value>::lowest()) ||
                        *values > static_cast<std::int64_t>(std::numeric_limits<t_value>::max()))
                    {
                        throw std::invalid_argument("A fast-start integer is out of range.");
                    }
                }
                return static_cast<t_value>(*values);
            }
        }

        /// Reads and validates a packed column before allocating any per-row records.
        /// @tparam t_value Logical value stored in each row of the column.
        template <class t_value>
        std::vector<ColumnScalar<t_value>> readPackedColumn(hid_t group, const char* name, std::size_t count)
        {
            using Scalar = ColumnScalar<t_value>;
            constexpr std::size_t k_width = k_columnComponents<t_value>;
            const Dataset dataset{H5Dopen2(group, name, H5P_DEFAULT)};
            const DataSpace space{H5Dget_space(dataset.id())};
            std::array<hsize_t, 2> shape{};
            if (H5Sget_simple_extent_ndims(space.id()) != (k_width == 1 ? 1 : 2) ||
                H5Sget_simple_extent_dims(space.id(), shape.data(), nullptr) < 0 ||
                shape[0] != count || (k_width != 1 && shape[1] != k_width))
            {
                throw std::invalid_argument(std::string("Invalid fast-start array dimensions: ") + name);
            }
            // The compile-time component count is positive.
            if (count > std::vector<Scalar>{}.max_size() / k_width)
            {
                throw std::length_error(std::string("Fast-start array is too large: ") + name);
            }
            if (count == 0)
            {
                return {};
            }
            std::vector<Scalar> values(count * k_width);
            checkRead(H5Dread(dataset.id(), nativeType<Scalar>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()), name);
            if constexpr (std::is_same_v<Scalar, double>)
            {
                if (!std::all_of(values.begin(), values.end(), [](Real value) { return isFinite(value); }))
                {
                    throw std::invalid_argument(std::string("Non-finite fast-start value: ") + name);
                }
            }
            return values;
        }

        /// Unpacks a file column into the corresponding record members.
        /// @tparam t_value Value stored in one row.
        /// @tparam t_assign Callback assigning a value to a row.
        template <class t_value, class t_assign>
        void readColumn(t_assign assign, hid_t group, const char* name, std::size_t count)
        {
            const auto values = readPackedColumn<t_value>(group, name, count);
            constexpr std::size_t k_width = k_columnComponents<t_value>;
            for (std::size_t row = 0; row < count; ++row)
            {
                assign(row, unpack<t_value>(values.data() + row * k_width));
            }
        }

        /// Encodes a single simulation setting or geometry property as one row.
        /// @tparam t_value Logical type of the property.
        template <class t_value>
        void writeValueColumn(hid_t group, const char* name, const t_value& value)
        {
            writeColumn(group, name, 1, [&](std::size_t) -> const auto& { return value; });
        }

        template <class t_value>
        t_value readValueColumn(hid_t group, const char* name)
        {
            t_value value{};
            readColumn<t_value>([&](std::size_t, const t_value& row) { value = row; }, group, name, 1);
            return value;
        }

        /// Writes the fields of a host table or an active subrange in checkpoint order.
        /// @tparam t_read Callable returning a stored row by reference for a given index.
        template <class t_read>
        void writeRows(const t_read& row, hid_t parent, const char* name, std::size_t count)
        {
            using Row = std::decay_t<decltype(row(std::size_t{}))>;
            const auto group = createGroup(parent, name);
            writeCount(group.id(), "row_count", count);
            const auto writeField = [&](const auto& field)
            {
                writeColumn(group.id(), field.first, count, [&](std::size_t index) -> const auto&
                {
                    return row(index).*field.second;
                });
            };
            std::apply([&](const auto&... field) { (writeField(field), ...); },
                       fields(static_cast<const Row*>(nullptr)));
        }

        template <class t_storage>
        void writeRows(const t_storage& storage, hid_t parent, const char* name)
        {
            writeRows([&](std::size_t index) -> const auto& { return storage.host(index); },
                      parent, name, storage.size());
        }

        template <class t_row>
        void readRows(
            std::vector<t_row>& rows, hid_t parent, const char* name,
            std::optional<std::size_t> expectedCount = std::nullopt)
        {
            const Group group{H5Gopen2(parent, name, H5P_DEFAULT)};
            const auto count = readCount(group.id(), "row_count");
            if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            {
                throw std::length_error(std::string("Fast-start table has too many indexed rows: ") + name);
            }
            if (expectedCount && count != *expectedCount)
            {
                throw std::invalid_argument(std::string("Unexpected fast-start table row count: ") + name);
            }

            // Verify the stored extent before allocating rows according to the file's count.
            const auto columns = fields(static_cast<const t_row*>(nullptr));
            const Dataset first{H5Dopen2(group.id(), std::get<0>(columns).first, H5P_DEFAULT)};
            const DataSpace space{H5Dget_space(first.id())};
            std::array<hsize_t, 2> shape{};
            const int rank = H5Sget_simple_extent_ndims(space.id());
            if ((rank != 1 && rank != 2) || H5Sget_simple_extent_dims(space.id(), shape.data(), nullptr) < 0 ||
                shape[0] != count)
            {
                throw std::invalid_argument(std::string("Invalid fast-start table length: ") + name);
            }

            rows.resize(count);
            const auto readField = [&](const auto& field)
            {
                using Member = std::remove_reference_t<decltype(rows[0].*field.second)>;
                using Value = std::conditional_t<std::is_same_v<Member, SurfaceTriangle::NodeIndices>,
                                                 FixedArray<int, 3>, Member>;
                readColumn<Value>([&](std::size_t index, const Value& value)
                {
                    if constexpr (std::is_array_v<Member>)
                    {
                        std::copy(value.begin(), value.end(), rows[index].*field.second);
                    }
                    else
                    {
                        rows[index].*field.second = value;
                    }
                }, group.id(), field.first, rows.size());
            };
            std::apply([&](const auto&... field) { (readField(field), ...); }, columns);
        }

        void writeGeometries(const GeometryStorage& geometries, hid_t parent)
        {
            const auto group = createGroup(parent, "geometries");
            writeCount(group.id(), "geometry_count", geometries.size());
            for (std::size_t geometryIndex = 0; geometryIndex < geometries.size(); ++geometryIndex)
            {
                const auto shape = createGroup(group.id(), std::to_string(geometryIndex).c_str());
                const auto& geometry = geometries.geometry(geometryIndex);
                writeValueColumn(shape.id(), "grid_origin", geometry.gridOrigin());
                writeValueColumn(shape.id(), "grid_node_counts_per_axis", geometry.gridNodeCountsPerAxis());
                writeValueColumn(shape.id(), "grid_spacing", geometry.gridSpacing());
                if (geometry.verletEnvelopeAxis() != LevelSetVerletEnvelopeAxis::None)
                {
                    writeValueColumn(shape.id(), "verlet_envelope_axis", geometry.verletEnvelopeAxis());
                }
                writeValueColumn(shape.id(), "volume", geometry.volume());
                writeValueColumn(shape.id(), "unit_density_inertia_tensor", geometry.unitDensityInertiaTensor());
                const auto samples = createGroup(shape.id(), "signed_distances");
                const auto sampleCount = geometries.signedDistanceCount(geometryIndex);
                writeCount(samples.id(), "row_count", sampleCount);
                writeArray(samples.id(), "value", geometries.signedDistanceData(geometryIndex), sampleCount);
                writeRows(
                    [&](std::size_t surfaceNodeIndex) -> const auto&
                    {
                        return geometries.surfaceNode(geometryIndex, surfaceNodeIndex);
                    },
                    shape.id(),
                    "surface_nodes",
                    geometries.surfaceNodeCount(geometryIndex));
                writeRows(
                    [&](std::size_t surfaceTriangleIndex) -> const auto&
                    {
                        return geometries.surfaceTriangle(geometryIndex, surfaceTriangleIndex);
                    },
                    shape.id(),
                    "surface_triangles",
                    geometries.surfaceTriangleCount(geometryIndex));
            }
        }

        void readGeometries(GeometryStorage& geometries, hid_t parent)
        {
            const Group group{H5Gopen2(parent, "geometries", H5P_DEFAULT)};
            const auto geometryCount = readCount(group.id(), "geometry_count");
            for (std::size_t geometryIndex = 0; geometryIndex < geometryCount; ++geometryIndex)
            {
                const Group shape{H5Gopen2(group.id(), std::to_string(geometryIndex).c_str(), H5P_DEFAULT)};
                GeometryInput input;
                const auto sdfGridOrigin = readValueColumn<Vec3>(shape.id(), "grid_origin");
                const auto sdfGridNodeCountsPerAxis =
                    readValueColumn<FixedArray<int, 3>>(shape.id(), "grid_node_counts_per_axis");
                input.setGrid(
                    sdfGridOrigin, sdfGridNodeCountsPerAxis, readValueColumn<Real>(shape.id(), "grid_spacing"));
                const htri_t hasVerletEnvelopeAxis = H5Lexists(shape.id(), "verlet_envelope_axis", H5P_DEFAULT);
                checkRead(hasVerletEnvelopeAxis, "verlet_envelope_axis");
                if (hasVerletEnvelopeAxis > 0)
                {
                    input.setVerletEnvelopeAxis(
                        readValueColumn<LevelSetVerletEnvelopeAxis>(shape.id(), "verlet_envelope_axis"));
                }
                input.setVolume(readValueColumn<Real>(shape.id(), "volume"));
                input.setUnitDensityInertiaTensor(readValueColumn<Mat3>(shape.id(), "unit_density_inertia_tensor"));
                const Group samples{H5Gopen2(shape.id(), "signed_distances", H5P_DEFAULT)};
                const auto sampleCount = readCount(samples.id(), "row_count");
                if (sampleCount > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                {
                    throw std::length_error("Fast-start table has too many indexed rows: signed_distances");
                }
                input.setSignedDistances(readPackedColumn<Real>(samples.id(), "value", sampleCount));
                std::vector<SurfaceNode> surfaceNodes;
                std::vector<SurfaceTriangle> surfaceTriangles;
                readRows(surfaceNodes, shape.id(), "surface_nodes");
                readRows(surfaceTriangles, shape.id(), "surface_triangles");
                input.setSurfaceNodes(std::move(surfaceNodes));
                input.setSurfaceTriangles(std::move(surfaceTriangles));
                geometries.add(input);
            }
        }

        /// Writes the scanned prefix of the current contact storage.
        template <class t_contacts>
        void writeContacts(
            const NeighborRangeStorage& ranges, const t_contacts& contacts, hid_t parent, const char* name)
        {
            const int activeCount = ranges.size() == 0 ? 0 : ranges.host(ranges.size() - 1).endOffset();
            if (activeCount < 0 || static_cast<std::size_t>(activeCount) > contacts.size())
            {
                throw std::logic_error("The active contacts exceed their host table.");
            }

            const auto group = createGroup(parent, name);
            writeRows(ranges, group.id(), "owner_ranges");
            writeRows([&](std::size_t index) -> const auto& { return contacts.host(index); },
                      group.id(), "contacts", static_cast<std::size_t>(activeCount));
        }

        bool validIndex(int index, std::size_t count)
        {
            return index >= 0 && static_cast<std::size_t>(index) < count;
        }

        /// Validates the range layout and the contact keys used by the next search.
        template <class t_contact, class t_owner_check>
        void readContacts(
            FastStartContactTable<t_contact>& table, const t_owner_check& ownsContact,
            hid_t parent, const char* name, std::size_t owners, std::size_t masters,
            std::size_t slaves, bool samePopulation)
        {
            const Group group{H5Gopen2(parent, name, H5P_DEFAULT)};
            readRows(table.ranges_, group.id(), "owner_ranges", owners);
            int previousEnd = 0;
            for (const auto& range : table.ranges_)
            {
                const int end = range.endOffset();
                if (end < previousEnd || range.count() != end - previousEnd)
                {
                    throw std::invalid_argument(std::string("Invalid fast-start contact ranges: ") + name);
                }
                previousEnd = end;
            }

            readRows(table.rows_, group.id(), "contacts", static_cast<std::size_t>(previousEnd));
            if (table.rows_.empty())
            {
                return;
            }
            std::vector<int> ownerBySlave(slaves, -1);
            for (std::size_t owner = 0; owner < table.ranges_.size(); ++owner)
            {
                const auto& range = table.ranges_[owner];
                const int ownerIndex = static_cast<int>(owner);
                for (int contactIndex = range.beginOffset(); contactIndex < range.endOffset(); ++contactIndex)
                {
                    const auto& contact = table.rows_[contactIndex];
                    const int master = contact.masterParticleIndex();
                    const int slave = contact.slaveParticleIndex();
                    if (!validIndex(master, masters) || !validIndex(slave, slaves) ||
                        (samePopulation && master == slave) || !ownsContact(contact, ownerIndex) ||
                        ownerBySlave[slave] == ownerIndex)
                    {
                        throw std::invalid_argument(std::string("Invalid fast-start contact key: ") + name);
                    }
                    ownerBySlave[slave] = ownerIndex;
                }
            }
        }

        template <class t_row>
        void validateRows(const std::vector<t_row>& rows, const char* name)
        {
            if (!std::all_of(rows.begin(), rows.end(), [](const auto& row) { return row.isValid(); }))
            {
                throw std::invalid_argument(std::string("Invalid fast-start model row in ") + name);
            }
        }

        template <class t_material>
        void validateMaterialPairs(const std::vector<t_material>& rows, std::size_t count, const char* name)
        {
            validateRows(rows, name);
            const auto size = count == 0 ? 0 : unorderedPairIndex(static_cast<int>(count - 1),
                                                                 static_cast<int>(count - 1)) + 1;
            if (static_cast<std::uint64_t>(size) != rows.size())
            {
                throw std::invalid_argument("Fast-start contact material table does not cover its particle materials.");
            }
            for (std::size_t index = 0; index < rows.size(); ++index)
            {
                const auto& row = rows[index];
                if (!validIndex(row.secondParticleMaterialIndex(), count) ||
                    static_cast<std::uint64_t>(unorderedPairIndex(row.firstParticleMaterialIndex(),
                                                                  row.secondParticleMaterialIndex())) != index)
                {
                    throw std::invalid_argument("Invalid fast-start contact material pair.");
                }
            }
        }

        /// Checks saved endpoints and the section area against the restored bond material before installation.
        void validateBonds(
            const std::vector<Bond>& bonds,
            const std::vector<BondMaterial>& materials,
            Bond::PairType pairType,
            std::size_t masterCount,
            std::size_t slaveCount)
        {
            for (const auto& bond : bonds)
            {
                const int master = bond.masterParticleIndex();
                const int slave = bond.slaveParticleIndex();
                if (bond.pairType() != pairType || !validIndex(master, masterCount) || !validIndex(slave, slaveCount) ||
                    (pairType != Bond::PairType::SphereLevelSet && master == slave) ||
                    !validIndex(bond.bondMaterialIndex(), materials.size()))
                {
                    throw std::invalid_argument("Fast-start bond has an invalid particle pair or material.");
                }
                const auto& material = materials[bond.bondMaterialIndex()];
                if (bond.crossSectionArea() < 0 || (material.isFractureEnabled() && bond.crossSectionArea() == 0))
                {
                    throw std::invalid_argument("Fast-start bond has an invalid cross-sectional area for its material.");
                }
            }
        }

        std::vector<int> validateModel(const FastStartData& data)
        {
            validateRows(data.particleMaterials_, "particle_materials");
            validateRows(data.bondMaterials_, "bond_materials");
            validateRows(data.spheres_, "spheres");
            validateRows(data.levelSetParticles_, "level_set_particles");
            validateMaterialPairs(
                data.linearContactMaterials_, data.particleMaterials_.size(), "linear_contact_materials");
            validateMaterialPairs(
                data.levelSetContactMaterials_, data.particleMaterials_.size(), "level_set_contact_materials");
            for (const auto& sphere : data.spheres_)
            {
                if (!validIndex(sphere.particleMaterialIndex(), data.particleMaterials_.size()))
                {
                    throw std::invalid_argument("Fast-start sphere has an invalid material.");
                }
            }

            std::vector<int> surfaceNodeEnds;
            surfaceNodeEnds.reserve(data.levelSetParticles_.size());
            std::size_t surfaceNodeCount = 0;
            for (const auto& particle : data.levelSetParticles_)
            {
                if (!validIndex(particle.particleMaterialIndex(), data.particleMaterials_.size()) ||
                    !validIndex(particle.geometryIndex(), data.geometries_.size()))
                {
                    throw std::invalid_argument("Fast-start level-set particle has an invalid material or geometry.");
                }
                const auto geometrySurfaceNodeCount = data.geometries_.surfaceNodeCount(particle.geometryIndex());
                if (geometrySurfaceNodeCount >
                    static_cast<std::size_t>(std::numeric_limits<int>::max()) - surfaceNodeCount)
                {
                    throw std::length_error("Fast-start surface-node owner count exceeds the index range.");
                }
                surfaceNodeCount += geometrySurfaceNodeCount;
                surfaceNodeEnds.push_back(static_cast<int>(surfaceNodeCount));
            }

            const auto spheres = data.spheres_.size();
            const auto levelSets = data.levelSetParticles_.size();
            const auto& materials = data.bondMaterials_;
            validateBonds(data.sphereSphereBonds_, materials, Bond::PairType::SphereSphere, spheres, spheres);
            validateBonds(data.sphereLevelSetBonds_, materials, Bond::PairType::SphereLevelSet, spheres, levelSets);
            validateBonds(
                data.levelSetLevelSetBonds_, materials, Bond::PairType::LevelSetLevelSet, levelSets, levelSets);
            return surfaceNodeEnds;
        }
    } // namespace

    void prepareOutputDirectory(
        const std::filesystem::path& outputDirectory,
        const std::filesystem::path& inputArchive,
        const std::filesystem::path& inputExtension)
    {
        const auto directory = std::filesystem::weakly_canonical(std::filesystem::absolute(outputDirectory));
        if (directory == directory.root_path())
        {
            throw std::invalid_argument("The solver output directory must be below the filesystem root.");
        }
        std::filesystem::create_directories(directory);
        const auto checkpointDirectory = directory / "checkpoint";
        if (std::filesystem::is_symlink(checkpointDirectory))
        {
            throw std::invalid_argument("The checkpoint directory cannot be a symbolic link.");
        }

        // Preserve the last published pair until its replacement is complete. Older runs
        // may also have a checkpoint directly under the output directory.
        for (const auto& folder : {directory, checkpointDirectory})
        {
            if (!std::filesystem::is_directory(folder))
            {
                continue;
            }
            const auto publishedExtension = findFastStartExtensionPath(folder / k_fastStartFileName);
            for (const auto& entry : std::filesystem::directory_iterator(folder))
            {
                if (entry.path() == checkpointDirectory && entry.is_directory())
                {
                    continue;
                }
                const auto entryPath = std::filesystem::weakly_canonical(entry.path());
                // A selected input may be nested inside the directory being cleared.
                const auto containsInput = [&entryPath](const std::filesystem::path& input)
                {
                    const auto relative = input.lexically_relative(entryPath);
                    return !relative.empty() && *relative.begin() != "..";
                };
                if (entry.path().filename() != k_fastStartFileName && entryPath != publishedExtension &&
                    !containsInput(inputArchive) && !containsInput(inputExtension))
                {
                    std::filesystem::remove_all(entry.path());
                }
            }
        }
    }

    std::filesystem::path findFastStartExtensionPath(const std::filesystem::path& path)
    {
        std::filesystem::path extensionPath;
        H5E_BEGIN_TRY
        {
            try
            {
                const File file{H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
                if (readScalar<std::int64_t>(file.id(), "format_version") == k_fastStartVersion &&
                    readScalar<std::int64_t>(file.id(), "solver_kind") == 1)
                {
                    const Group simulation{H5Gopen2(file.id(), "simulation", H5P_DEFAULT)};
                    const auto demStep = readCount(simulation.id(), "step_index");
                    openFastStartExtension(extensionPath, path, file.id(), {}, demStep);
                }
            }
            catch (const std::exception&)
            {
                extensionPath.clear();
            }
        }
        H5E_END_TRY;
        return extensionPath;
    }

    void readFastStartFile(
        FastStartData& data,
        const std::filesystem::path& path,
        const std::function<void(const FastStartFile&, const FastStartData&)>& readExtension,
        std::string_view extensionKind)
    {
        const File file{H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        const auto version = readScalar<std::int64_t>(file.id(), "format_version");
        if (version != k_fastStartVersion && version != k_contactTableVersion)
        {
            throw std::invalid_argument("Unsupported Gamma fast-start version.");
        }
        const bool hasExtension = !extensionKind.empty();
        if (readScalar<std::int64_t>(file.id(), "solver_kind") != static_cast<std::int64_t>(hasExtension) ||
            (version != k_fastStartVersion && hasExtension && extensionKind != "sph"))
        {
            throw std::invalid_argument("The fast-start file belongs to a different solver type.");
        }
        const Group simulation{H5Gopen2(file.id(), "simulation", H5P_DEFAULT)};
        data.stepIndex_ = readCount(simulation.id(), "step_index");
        data.extensionPath_.clear();
        std::optional<File> extension;
        if (hasExtension && version == k_fastStartVersion)
        {
            extension.emplace(
                openFastStartExtension(data.extensionPath_, path, file.id(), extensionKind, data.stepIndex_));
        }
        data.time_ = readScalar<Real>(simulation.id(), "time");
        data.timeStep_ = readScalar<Real>(simulation.id(), "time_step");
        data.minimumBoundary_ = readValueColumn<Vec3>(simulation.id(), "minimum_boundary");
        data.maximumBoundary_ = readValueColumn<Vec3>(simulation.id(), "maximum_boundary");
        data.gravity_ = readValueColumn<Vec3>(simulation.id(), "gravity");
        const auto axes = readValueColumn<FixedArray<int, 3>>(simulation.id(), "periodic_axes");
        if (!isFiniteNonnegative(data.time_) || (!isFinite(data.timeStep_) || data.timeStep_ <= 0))
        {
            throw std::invalid_argument("Invalid time metadata in the fast-start file.");
        }
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            if ((axes[axis] != 0 && axes[axis] != 1) || data.minimumBoundary_[axis] > data.maximumBoundary_[axis])
            {
                throw std::invalid_argument("Invalid domain metadata in the fast-start file.");
            }
            data.periodicAxes_[axis] = axes[axis] != 0;
        }

        const Group model{H5Gopen2(file.id(), "model", H5P_DEFAULT)};
        readRows(data.particleMaterials_, model.id(), "particle_materials");
        readRows(data.bondMaterials_, model.id(), "bond_materials");
        readRows(data.linearContactMaterials_, model.id(), "linear_contact_materials");
        readRows(data.levelSetContactMaterials_, model.id(), "level_set_contact_materials");
        readGeometries(data.geometries_, model.id());

        const Group state{H5Gopen2(file.id(), "state", H5P_DEFAULT)};
        readRows(data.spheres_, state.id(), "spheres");
        readRows(data.levelSetParticles_, state.id(), "level_set_particles");
        readRows(data.sphereSphereBonds_, state.id(), "sphere_sphere_bonds");
        readRows(data.sphereLevelSetBonds_, state.id(), "sphere_level_set_bonds");
        readRows(data.levelSetLevelSetBonds_, state.id(), "level_set_level_set_bonds");

        const auto surfaceNodeEnds = validateModel(data);
        const auto globalSurfaceNodeCount =
            surfaceNodeEnds.empty() ? 0 : static_cast<std::size_t>(surfaceNodeEnds.back());
        const auto spheres = data.spheres_.size();
        const auto levelSets = data.levelSetParticles_.size();
        const auto ownsSphereContact = [](const SphereRelatedContact& contact, int owner)
        {
            return contact.masterParticleIndex() == owner;
        };
        const auto ownsNodeContact = [&](const LevelSetContact& contact, int owner)
        {
            const int master = contact.masterParticleIndex();
            return contact.globalSurfaceNodeIndex() == owner && owner < surfaceNodeEnds[master] &&
                   (master == 0 || owner >= surfaceNodeEnds[master - 1]);
        };
        readContacts(data.sphereSphereContacts_, ownsSphereContact,
                     state.id(), "sphere_sphere_contacts", spheres, spheres, spheres, true);
        readContacts(data.sphereLevelSetContacts_, ownsSphereContact,
                     state.id(), "sphere_level_set_contacts", spheres, spheres, levelSets, false);
        readContacts(data.levelSetLevelSetContacts_, ownsNodeContact,
                     state.id(), "level_set_level_set_contacts", globalSurfaceNodeCount, levelSets, levelSets, true);
        readExtension(FastStartFile{extension ? extension->id() : file.id()}, data);
    }

    void writeFastStartFile(
        const std::filesystem::path& path,
        const FastStartOutput& output,
        const std::function<void(const FastStartFile&)>& writeExtension,
        std::string_view extensionKind)
    {
        const bool hasExtension = !extensionKind.empty();
        if (hasExtension && !isExtensionKind(extensionKind))
        {
            throw std::invalid_argument("Invalid fast-start extension kind.");
        }

        std::string checkpointID;
        std::filesystem::path sidecarPath;
        if (hasExtension)
        {
            do
            {
                checkpointID = generateCheckpointID();
                sidecarPath = path.parent_path() / extensionFileName(extensionKind, checkpointID);
            }
            while (std::filesystem::exists(std::filesystem::symlink_status(sidecarPath)));
        }

        const auto writeMain = [&](hid_t file)
        {
            writeScalar(file, "format_version", hasExtension ? k_fastStartVersion : k_contactTableVersion);
            writeScalar(file, "solver_kind", static_cast<std::int64_t>(hasExtension));
            if (hasExtension)
            {
                writeTextAttribute(file, "extension_kind", extensionKind);
                writeTextAttribute(file, "checkpoint_id", checkpointID);
                writeTextAttribute(file, "extension_file", sidecarPath.filename().string());
            }
            const auto simulation = createGroup(file, "simulation");
            writeCount(simulation.id(), "step_index", output.stepIndex_);
            writeScalar(simulation.id(), "time", output.time_);
            writeScalar(simulation.id(), "time_step", output.timeStep_);
            writeValueColumn(simulation.id(), "minimum_boundary", output.minimumBoundary_);
            writeValueColumn(simulation.id(), "maximum_boundary", output.maximumBoundary_);
            writeValueColumn(simulation.id(), "gravity", output.gravity_);
            writeValueColumn(simulation.id(), "periodic_axes", FixedArray<int, 3>{
                output.periodicAxes_[0], output.periodicAxes_[1], output.periodicAxes_[2]});

            const auto model = createGroup(file, "model");
            writeRows(output.particleMaterials_, model.id(), "particle_materials");
            writeRows(output.bondMaterials_, model.id(), "bond_materials");
            writeRows(output.linearContactMaterials_, model.id(), "linear_contact_materials");
            writeRows(output.levelSetContactMaterials_, model.id(), "level_set_contact_materials");
            writeGeometries(output.geometries_, model.id());

            const auto state = createGroup(file, "state");
            writeRows(output.spheres_, state.id(), "spheres");
            writeRows(output.levelSetParticles_, state.id(), "level_set_particles");
            writeRows(output.sphereSphere_.bonds(), state.id(), "sphere_sphere_bonds");
            writeRows(output.sphereLevelSet_.bonds(), state.id(), "sphere_level_set_bonds");
            writeRows(output.levelSetLevelSet_.bonds(), state.id(), "level_set_level_set_bonds");
            writeContacts(output.sphereSphere_.contactRanges(), output.sphereSphere_.contacts(),
                          state.id(), "sphere_sphere_contacts");
            writeContacts(output.sphereLevelSet_.contactRanges(), output.sphereLevelSet_.contacts(),
                          state.id(), "sphere_level_set_contacts");
            writeContacts(output.levelSetLevelSet_.nodeContactRanges(), output.levelSetLevelSet_.contacts(),
                          state.id(), "level_set_level_set_contacts");
        };
        if (!hasExtension)
        {
            writeFile(path, [&](hid_t file)
            {
                writeMain(file);
                writeExtension(FastStartFile{file});
            });
            return;
        }

        auto pendingMainPath = sidecarPath;
        pendingMainPath += ".main";
        writeFile(sidecarPath, [&](hid_t file)
        {
            writeTextAttribute(file, "extension_kind", extensionKind);
            writeTextAttribute(file, "checkpoint_id", checkpointID);
            writeCount(file, "dem_step", output.stepIndex_);
            writeExtension(FastStartFile{file});
        });

        bool mainStaged = false;
        try
        {
            writeFile(pendingMainPath, writeMain);
            mainStaged = true;
            // The stable main file is the commit point for the whole generation.
            std::filesystem::rename(pendingMainPath, path);
        }
        catch (...)
        {
            std::error_code error;
            if (mainStaged)
            {
                std::filesystem::remove(pendingMainPath, error);
            }
            std::filesystem::remove(sidecarPath, error);
            throw;
        }
    }
} // namespace fundem
