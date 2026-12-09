/// @file FastStart.cpp
#include "data/FastStart.h"

#include "data/AnimationOutput.h"
#include "math/Indexing.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

namespace fundem
{
    namespace
    {
        using namespace outputDetail;
        constexpr std::int64_t k_fastStartVersion = 1;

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

        auto fields(const ContactHistoryRange*)
        {
            return std::make_tuple(
                column("end_offset", ContactHistoryRange::EndOffsetField::k_member));
        }

        auto fields(const SphereRelatedContactHistory*)
        {
            return std::make_tuple(
                column("slave_particle_index", SphereRelatedContactHistory::SlaveParticleIndexField::k_member),
                column("sliding_spring_deformation", SphereRelatedContactHistory::SlidingSpringDeformationField::k_member),
                column("rolling_spring_deformation", SphereRelatedContactHistory::RollingSpringDeformationField::k_member),
                column("torsional_spring_deformation", SphereRelatedContactHistory::TorsionalSpringDeformationField::k_member),
                column("normal", SphereRelatedContactHistory::NormalField::k_member));
        }

        auto fields(const LevelSetContactHistory*)
        {
            return std::make_tuple(
                column("slave_particle_index", LevelSetContactHistory::SlaveParticleIndexField::k_member),
                column("tangential_spring_deformation", LevelSetContactHistory::TangentialSpringDeformationField::k_member));
        }

        auto fields(const SignedDistance*)
        {
            return std::make_tuple(
                column("value", SignedDistance::ValueField::k_member));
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

        void checkRead(herr_t status, const char* name)
        {
            if (status < 0)
            {
                throw std::runtime_error(std::string("Cannot read fast-start value: ") + name);
            }
        }

        template <class t_scalar>
        hid_t nativeType()
        {
            return std::is_same_v<t_scalar, double> ? H5T_NATIVE_DOUBLE : H5T_NATIVE_INT64;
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

        template <class t_value>
        constexpr bool k_isIndexTriple = std::is_same_v<t_value, FixedArray<int, 3>>;

        template <class t_value>
        constexpr std::size_t k_components =
            std::is_same_v<t_value, Vec3> || k_isIndexTriple<t_value> ? 3 :
            std::is_same_v<t_value, Quaternion> ? 4 : std::is_same_v<t_value, Mat3> ? 9 : 1;

        template <class t_value>
        using ColumnScalar = std::conditional_t<
            std::is_integral_v<t_value> || std::is_enum_v<t_value> || k_isIndexTriple<t_value>, std::int64_t, double>;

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

        template <class t_value, class t_assign>
        void readColumn(t_assign assign, hid_t group, const char* name, std::size_t count)
        {
            using Scalar = ColumnScalar<t_value>;
            constexpr std::size_t k_width = k_components<t_value>;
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
                return;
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
            for (std::size_t row = 0; row < count; ++row)
            {
                assign(row, unpack<t_value>(values.data() + row * k_width));
            }
        }

        template <class t_value>
        void writeValueColumn(hid_t group, const char* name, const t_value& value)
        {
            if constexpr (k_isIndexTriple<t_value>)
            {
                const std::int64_t indices[]{value[0], value[1], value[2]};
                writeArray(group, name, indices, 1, 3);
            }
            else
            {
                writeColumn(group, name, 1, [&](std::size_t) -> const auto& { return value; });
            }
        }

        template <class t_value>
        t_value readValueColumn(hid_t group, const char* name)
        {
            t_value value{};
            readColumn<t_value>([&](std::size_t, const t_value& row) { value = row; }, group, name, 1);
            return value;
        }

        template <class t_read>
        void writeRows(const t_read& row, hid_t parent, const char* name, std::size_t count)
        {
            using Row = std::decay_t<decltype(row(std::size_t{}))>;
            const auto group = createGroup(parent, name);
            writeCount(group.id(), "row_count", count);
            const auto writeField = [&](const auto& field)
            {
                using Value = std::remove_cv_t<std::remove_reference_t<decltype(row(0).*field.second)>>;
                if constexpr (k_isIndexTriple<Value> || std::is_same_v<Value, SurfaceTriangle::NodeIndices>)
                {
                    std::vector<std::int64_t> indices;
                    for (std::size_t index = 0; index < count; ++index)
                    {
                        const auto& value = row(index).*field.second;
                        indices.insert(indices.end(), {value[0], value[1], value[2]});
                    }
                    writeArray(group.id(), field.first, indices.data(), count, 3);
                }
                else
                {
                    writeColumn(group.id(), field.first, count, [&](std::size_t index) -> const auto&
                    {
                        return row(index).*field.second;
                    });
                }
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
        void readRows(std::vector<t_row>& rows, hid_t parent, const char* name)
        {
            const Group group{H5Gopen2(parent, name, H5P_DEFAULT)};
            const auto count = readCount(group.id(), "row_count");
            if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            {
                throw std::length_error(std::string("Fast-start table has too many indexed rows: ") + name);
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
            for (std::size_t index = 0; index < geometries.size(); ++index)
            {
                const auto shape = createGroup(group.id(), std::to_string(index).c_str());
                const auto& geometry = geometries.geometry(index);
                writeValueColumn(shape.id(), "grid_origin", geometry.gridOrigin());
                writeValueColumn(shape.id(), "grid_node_counts_per_axis", geometry.gridNodeCountsPerAxis());
                writeValueColumn(shape.id(), "grid_spacing", geometry.gridSpacing());
                writeValueColumn(shape.id(), "volume", geometry.volume());
                writeValueColumn(shape.id(), "unit_density_inertia_tensor", geometry.unitDensityInertiaTensor());
                writeRows([&](std::size_t row) -> const auto& { return geometries.signedDistance(index, row); },
                          shape.id(), "signed_distances", geometries.signedDistanceCount(index));
                writeRows([&](std::size_t row) -> const auto& { return geometries.surfaceNode(index, row); },
                          shape.id(), "surface_nodes", geometries.surfaceNodeCount(index));
                writeRows([&](std::size_t row) -> const auto& { return geometries.surfaceTriangle(index, row); },
                          shape.id(), "surface_triangles", geometries.surfaceTriangleCount(index));
            }
        }

        void readGeometries(GeometryStorage& geometries, hid_t parent)
        {
            const Group group{H5Gopen2(parent, "geometries", H5P_DEFAULT)};
            const auto count = readCount(group.id(), "geometry_count");
            for (std::size_t index = 0; index < count; ++index)
            {
                const Group shape{H5Gopen2(group.id(), std::to_string(index).c_str(), H5P_DEFAULT)};
                GeometryInput input;
                const auto origin = readValueColumn<Vec3>(shape.id(), "grid_origin");
                const auto dimensions = readValueColumn<FixedArray<int, 3>>(shape.id(), "grid_node_counts_per_axis");
                input.setGrid(origin, dimensions, readValueColumn<Real>(shape.id(), "grid_spacing"));
                input.setVolume(readValueColumn<Real>(shape.id(), "volume"));
                input.setUnitDensityInertiaTensor(readValueColumn<Mat3>(shape.id(), "unit_density_inertia_tensor"));
                std::vector<SignedDistance> distances;
                std::vector<SurfaceNode> nodes;
                std::vector<SurfaceTriangle> triangles;
                readRows(distances, shape.id(), "signed_distances");
                readRows(nodes, shape.id(), "surface_nodes");
                readRows(triangles, shape.id(), "surface_triangles");
                input.setSignedDistances(std::move(distances));
                input.setSurfaceNodes(std::move(nodes));
                input.setSurfaceTriangles(std::move(triangles));
                geometries.add(input);
            }
        }

        template <class t_interactions>
        void writeHistory(const t_interactions& interactions, hid_t parent, const char* name)
        {
            const auto group = createGroup(parent, name);
            const auto& ranges = interactions.contactHistoryRanges();
            const auto& contacts = interactions.contactHistories();
            const auto count = ranges.size() == 0 ? 0 : static_cast<std::size_t>(ranges.host(ranges.size() - 1).endOffset());
            if (count > contacts.size())
            {
                throw std::logic_error("The active contact history exceeds its host table.");
            }
            writeRows(ranges, group.id(), "owner_ranges");
            writeRows([&](std::size_t index) -> const auto& { return contacts.host(index); },
                      group.id(), "contacts", count);
        }

        template <class t_history>
        void readHistory(FastStartContactHistory<t_history>& batch, hid_t parent, const char* name,
                         std::size_t owners, std::size_t slaves)
        {
            const Group group{H5Gopen2(parent, name, H5P_DEFAULT)};
            readRows(batch.ranges, group.id(), "owner_ranges");
            readRows(batch.rows, group.id(), "contacts");
            if (batch.ranges.size() != owners)
            {
                throw std::invalid_argument("Fast-start history owner count does not match its model.");
            }
            int previousEnd = 0;
            for (const auto& owner : batch.ranges)
            {
                const int end = owner.endOffset();
                if (end < previousEnd || static_cast<std::size_t>(end) > batch.rows.size())
                {
                    throw std::invalid_argument("Invalid fast-start contact history offsets.");
                }
                previousEnd = end;
            }
            if (static_cast<std::size_t>(previousEnd) != batch.rows.size())
            {
                throw std::invalid_argument("Fast-start history does not cover its saved contact rows.");
            }
            for (const auto& row : batch.rows)
            {
                const int slave = row.slaveParticleIndex();
                if (slave < 0 || static_cast<std::size_t>(slave) >= slaves)
                {
                    throw std::invalid_argument("Fast-start contact history refers to an invalid slave particle.");
                }
            }
        }

        bool validIndex(int index, std::size_t count)
        {
            return index >= 0 && static_cast<std::size_t>(index) < count;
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

        void validateBonds(const std::vector<Bond>& bonds, Bond::PairType type,
                           std::size_t masters, std::size_t slaves, std::size_t materials)
        {
            validateRows(bonds, "bonds");
            for (const auto& bond : bonds)
            {
                if (bond.pairType() != type || !validIndex(bond.masterParticleIndex(), masters) ||
                    !validIndex(bond.slaveParticleIndex(), slaves) || !validIndex(bond.bondMaterialIndex(), materials))
                {
                    throw std::invalid_argument("Fast-start bond has an invalid particle pair or material.");
                }
            }
        }

        std::size_t validateModel(const FastStartData& data)
        {
            validateRows(data.particleMaterials, "particle_materials");
            validateRows(data.bondMaterials, "bond_materials");
            validateRows(data.spheres, "spheres");
            validateRows(data.levelSetParticles, "level_set_particles");
            validateMaterialPairs(data.linearContactMaterials, data.particleMaterials.size(), "linear_contact_materials");
            validateMaterialPairs(data.levelSetContactMaterials, data.particleMaterials.size(), "level_set_contact_materials");
            for (const auto& sphere : data.spheres)
            {
                if (!validIndex(sphere.particleMaterialIndex(), data.particleMaterials.size()))
                {
                    throw std::invalid_argument("Fast-start sphere has an invalid material.");
                }
            }

            std::size_t surfaceNodeCount = 0;
            for (const auto& particle : data.levelSetParticles)
            {
                if (!validIndex(particle.particleMaterialIndex(), data.particleMaterials.size()) ||
                    !validIndex(particle.geometryIndex(), data.geometries.size()))
                {
                    throw std::invalid_argument("Fast-start level-set particle has an invalid material or geometry.");
                }
                const auto nodeCount = data.geometries.surfaceNodeCount(particle.geometryIndex());
                if (nodeCount > static_cast<std::size_t>(std::numeric_limits<int>::max()) - surfaceNodeCount)
                {
                    throw std::length_error("Fast-start surface-node owner count exceeds the index range.");
                }
                surfaceNodeCount += nodeCount;
            }

            const auto spheres = data.spheres.size();
            const auto levelSets = data.levelSetParticles.size();
            const auto materials = data.bondMaterials.size();
            validateBonds(data.sphereSphereBonds, Bond::PairType::SphereSphere, spheres, spheres, materials);
            validateBonds(data.sphereLevelSetBonds, Bond::PairType::SphereLevelSet, spheres, levelSets, materials);
            validateBonds(data.levelSetLevelSetBonds, Bond::PairType::LevelSetLevelSet, levelSets, levelSets, materials);
            return surfaceNodeCount;
        }
    } // namespace

    void readFastStartFile(
        FastStartData& data,
        const std::filesystem::path& path,
        const std::function<void(const FastStartFile&, const FastStartData&)>& readExtension,
        bool expectsSPH)
    {
        const File file{H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        if (readScalar<std::int64_t>(file.id(), "format_version") != k_fastStartVersion)
        {
            throw std::invalid_argument("Unsupported Gamma fast-start version.");
        }
        if (readScalar<std::int64_t>(file.id(), "solver_kind") != static_cast<std::int64_t>(expectsSPH))
        {
            throw std::invalid_argument("The fast-start file belongs to a different solver type.");
        }
        const Group simulation{H5Gopen2(file.id(), "simulation", H5P_DEFAULT)};
        data.stepIndex = readCount(simulation.id(), "step_index");
        data.time = readScalar<Real>(simulation.id(), "time");
        data.timeStep = readScalar<Real>(simulation.id(), "time_step");
        data.minimumBoundary = readValueColumn<Vec3>(simulation.id(), "minimum_boundary");
        data.maximumBoundary = readValueColumn<Vec3>(simulation.id(), "maximum_boundary");
        data.gravity = readValueColumn<Vec3>(simulation.id(), "gravity");
        const auto axes = readValueColumn<FixedArray<int, 3>>(simulation.id(), "periodic_axes");
        if (!isFiniteNonnegative(data.time) || (!isFinite(data.timeStep) || data.timeStep <= 0))
        {
            throw std::invalid_argument("Invalid time metadata in the fast-start file.");
        }
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            if ((axes[axis] != 0 && axes[axis] != 1) || data.minimumBoundary[axis] > data.maximumBoundary[axis])
            {
                throw std::invalid_argument("Invalid domain metadata in the fast-start file.");
            }
            data.periodicAxes[axis] = axes[axis] != 0;
        }

        const Group model{H5Gopen2(file.id(), "model", H5P_DEFAULT)};
        readRows(data.particleMaterials, model.id(), "particle_materials");
        readRows(data.bondMaterials, model.id(), "bond_materials");
        readRows(data.linearContactMaterials, model.id(), "linear_contact_materials");
        readRows(data.levelSetContactMaterials, model.id(), "level_set_contact_materials");
        readGeometries(data.geometries, model.id());

        const Group state{H5Gopen2(file.id(), "state", H5P_DEFAULT)};
        readRows(data.spheres, state.id(), "spheres");
        readRows(data.levelSetParticles, state.id(), "level_set_particles");
        readRows(data.sphereSphereBonds, state.id(), "sphere_sphere_bonds");
        readRows(data.sphereLevelSetBonds, state.id(), "sphere_level_set_bonds");
        readRows(data.levelSetLevelSetBonds, state.id(), "level_set_level_set_bonds");

        const auto nodes = validateModel(data);
        const auto spheres = data.spheres.size();
        const auto levelSets = data.levelSetParticles.size();
        readHistory(data.sphereSphereHistory, state.id(), "sphere_sphere_history", spheres, spheres);
        readHistory(data.sphereLevelSetHistory, state.id(), "sphere_level_set_history", spheres, levelSets);
        readHistory(data.levelSetLevelSetHistory, state.id(), "level_set_level_set_history", nodes, levelSets);
        readExtension(FastStartFile{file.id()}, data);
    }

    void writeFastStartFile(
        const std::filesystem::path& path,
        const FastStartOutput& output,
        const std::function<void(const FastStartFile&)>& writeExtension,
        bool containsSPH)
    {
        writeFile(path, [&](hid_t file)
        {
            writeScalar(file, "format_version", k_fastStartVersion);
            writeScalar(file, "solver_kind", static_cast<std::int64_t>(containsSPH));
            const auto simulation = createGroup(file, "simulation");
            writeCount(simulation.id(), "step_index", output.stepIndex);
            writeScalar(simulation.id(), "time", output.time);
            writeScalar(simulation.id(), "time_step", output.timeStep);
            writeValueColumn(simulation.id(), "minimum_boundary", output.minimumBoundary);
            writeValueColumn(simulation.id(), "maximum_boundary", output.maximumBoundary);
            writeValueColumn(simulation.id(), "gravity", output.gravity);
            writeValueColumn(simulation.id(), "periodic_axes", FixedArray<int, 3>{
                output.periodicAxes[0], output.periodicAxes[1], output.periodicAxes[2]});

            const auto model = createGroup(file, "model");
            writeRows(output.particleMaterials, model.id(), "particle_materials");
            writeRows(output.bondMaterials, model.id(), "bond_materials");
            writeRows(output.linearContactMaterials, model.id(), "linear_contact_materials");
            writeRows(output.levelSetContactMaterials, model.id(), "level_set_contact_materials");
            writeGeometries(output.geometries, model.id());

            const auto state = createGroup(file, "state");
            writeRows(output.spheres, state.id(), "spheres");
            writeRows(output.levelSetParticles, state.id(), "level_set_particles");
            writeRows(output.sphereSphere.bonds(), state.id(), "sphere_sphere_bonds");
            writeRows(output.sphereLevelSet.bonds(), state.id(), "sphere_level_set_bonds");
            writeRows(output.levelSetLevelSet.bonds(), state.id(), "level_set_level_set_bonds");
            writeHistory(output.sphereSphere, state.id(), "sphere_sphere_history");
            writeHistory(output.sphereLevelSet, state.id(), "sphere_level_set_history");
            writeHistory(output.levelSetLevelSet, state.id(), "level_set_level_set_history");
            writeExtension(FastStartFile{file});
        });
    }
} // namespace fundem
