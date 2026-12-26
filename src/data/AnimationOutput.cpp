/// @file AnimationOutput.cpp
#include "AnimationOutput.h"

#include "data/Hdf5IO.h"

#include <array>
#include <iterator>
#include <limits>
#include <numeric>

namespace fundem
{
    namespace outputDetail
    {
        /// Writes an array of names using the scene's UTF-8 string convention.
        /// @tparam t_count Number of names in the array.
        template <std::size_t t_count>
        void writeNames(const std::array<const char*, t_count>& names, hid_t group, const char* name)
        {
            const DataType type{H5Tcopy(H5T_C_S1)};
            checkWrite(H5Tset_size(type.id(), H5T_VARIABLE), name);
            checkWrite(H5Tset_cset(type.id(), H5T_CSET_UTF8), name);
            const hsize_t count = t_count;
            const DataSpace space{H5Screate_simple(1, &count, nullptr)};
            const Dataset dataset{H5Dcreate2(group, name, type.id(), space.id(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)};
            checkWrite(H5Dwrite(dataset.id(), type.id(), H5S_ALL, H5S_ALL, H5P_DEFAULT, names.data()), name);
        }

        /// Writes a VTKHDF type and version on a dataset group.
        void writeVtkType(hid_t group, const char* type)
        {
            writeTextAttribute(group, "Type", type);
            const hsize_t length = 2;
            const DataSpace space{H5Screate_simple(1, &length, nullptr)};
            const std::int64_t version[]{2, 5};
            writeAttribute(group, "Version", H5T_STD_I64LE, H5T_NATIVE_INT64, version, space.id());
        }

        /// Creates a display block and links it into the VTK assembly.
        Group createPolyData(const std::string& name, hid_t vtk, hid_t assembly, std::size_t pointCount)
        {
            auto block = createGroup(vtk, name.c_str());
            writeVtkType(block.id(), "PolyData");
            const auto points = static_cast<std::int64_t>(pointCount);
            writeArray(block.id(), "NumberOfPoints", &points, 1);
            checkWrite(H5Lcreate_soft(("/VTKHDF/" + name).c_str(), assembly, name.c_str(), H5P_DEFAULT, H5P_DEFAULT),
                       name);
            return block;
        }

        /// Writes a VTK cell section with a fixed number of points per cell. An empty section has one zero offset.
        void writeVtkCells(
            const std::vector<std::int64_t>& connectivity,
            hid_t block,
            const char* vtkCellGroupName,
            std::int64_t pointsPerVtkCell)
        {
            // The caller selects a positive number of points per VTK cell.
            const auto vtkCellCount = static_cast<std::int64_t>(connectivity.size()) / pointsPerVtkCell;
            const auto connectivityIndexCount = static_cast<std::int64_t>(connectivity.size());
            const auto vtkCellGroup = createGroup(block, vtkCellGroupName);
            std::vector<std::int64_t> vtkCellOffsets(static_cast<std::size_t>(vtkCellCount) + 1);
            for (std::int64_t vtkOffsetIndex = 0; vtkOffsetIndex <= vtkCellCount; ++vtkOffsetIndex)
            {
                vtkCellOffsets[static_cast<std::size_t>(vtkOffsetIndex)] = vtkOffsetIndex * pointsPerVtkCell;
            }
            writeArray(vtkCellGroup.id(), "NumberOfCells", &vtkCellCount, 1);
            writeArray(vtkCellGroup.id(), "NumberOfConnectivityIds", &connectivityIndexCount, 1);
            writeArray(vtkCellGroup.id(), "Connectivity", connectivity.data(), connectivity.size());
            writeArray(vtkCellGroup.id(), "Offsets", vtkCellOffsets.data(), vtkCellOffsets.size());
        }

        /// Writes the four VTK PolyData cell sections. Rows without triangles are displayed as vertices.
        void writePolyDataCells(const std::vector<std::int64_t>& triangles, hid_t block, std::size_t pointCount)
        {
            std::vector<std::int64_t> vertices(triangles.empty() ? pointCount : 0);
            std::iota(vertices.begin(), vertices.end(), std::int64_t{0});
            writeVtkCells(vertices, block, "Vertices", 1);
            writeVtkCells({}, block, "Lines", 2);
            writeVtkCells(triangles, block, "Polygons", 3);
            writeVtkCells({}, block, "Strips", 3);
        }

        /// Maps particle rows to one ID space while keeping IDs stable when either table grows.
        std::int64_t bodyId(std::size_t row, bool isLevelSet) noexcept
        {
            return 2 * static_cast<std::int64_t>(row) + static_cast<int>(isLevelSet);
        }

        /// Writes the active count and the endpoint IDs in slave-to-master normal order.
        /// @tparam t_storage Table of contact or bond rows.
        template <class t_storage>
        void writeInteractionHeader(const t_storage& rows, hid_t group, std::size_t count, Bond::PairType pairType)
        {
            const auto activeCount = static_cast<std::int64_t>(count);
            const DataSpace scalar{H5Screate(H5S_SCALAR)};
            writeAttribute(group, "count", H5T_STD_I64LE, H5T_NATIVE_INT64, &activeCount, scalar.id());
            writeColumn(group, "id1", count, [&](std::size_t rowIndex)
            {
                return bodyId(rows.host(rowIndex).slaveParticleIndex(), pairType != Bond::PairType::SphereSphere);
            });
            writeColumn(group, "id2", count, [&](std::size_t rowIndex)
            {
                return bodyId(rows.host(rowIndex).masterParticleIndex(), pairType == Bond::PairType::LevelSetLevelSet);
            });
        }

        /// Writes registered extra columns through their stored member readers.
        /// @tparam t_row Particle, contact or bond type matching the host table and selected fields.
        template <class t_row>
        void writeExtraFields(const OutputFields<t_row>& fields, const HostDeviceStorage<t_row>& rows,
                              hid_t group, std::size_t count)
        {
            fields.visit([&](const std::string& name, auto read)
            {
                writeColumn(group, name.c_str(), count, [&](std::size_t rowIndex) -> decltype(auto)
                {
                    return read(rows.host(rowIndex));
                });
            });
        }

        /// Writes one body display group and its selected additional attributes.
        /// @tparam t_particle Particle type whose host positions and fields are available.
        template <class t_particle>
        void writeParticles(const HostDeviceStorage<t_particle>& particles, const OutputFields<t_particle>& extraFields,
                            hid_t vtk, hid_t assembly, hid_t extension, const char* name)
        {
            static constexpr bool k_isLevelSet = std::is_same_v<t_particle, LevelSetParticle>;
            const std::size_t count = particles.size();
            const auto block = createPolyData(name, vtk, assembly, count);
            writeColumn(block.id(), "Points", count, [&](std::size_t rowIndex)
            {
                return particles.host(rowIndex).position();
            });
            writePolyDataCells({}, block.id(), count);
            const auto pointData = createGroup(block.id(), "PointData");
            writeColumn(pointData.id(), "body_id", count, [](std::size_t rowIndex)
            {
                return bodyId(rowIndex, k_isLevelSet);
            });
            writeColumn(pointData.id(), "shape_type", count, [](std::size_t)
            {
                return static_cast<int>(k_isLevelSet);
            });
            writeColumn(pointData.id(), "velocity", count, [&](std::size_t rowIndex)
            {
                return particles.host(rowIndex).velocity();
            });
            writeColumn(pointData.id(), "radius", count, [&](std::size_t rowIndex)
            {
                if constexpr (k_isLevelSet)
                {
                    return std::numeric_limits<Real>::quiet_NaN();
                }
                else
                {
                    return particles.host(rowIndex).radius();
                }
            });
            writeColumn(pointData.id(), "geometry_id", count, [&](std::size_t rowIndex)
            {
                if constexpr (k_isLevelSet)
                {
                    return particles.host(rowIndex).geometryIndex();
                }
                else
                {
                    return -1;
                }
            });
            writeColumn(pointData.id(), "orientation", count, [&](std::size_t rowIndex)
            {
                if constexpr (k_isLevelSet)
                {
                    return particles.host(rowIndex).orientation();
                }
                else
                {
                    const Real missing = std::numeric_limits<Real>::quiet_NaN();
                    return Quaternion{missing, missing, missing, missing};
                }
            });
            if (!extraFields.empty())
            {
                const auto extra = createGroup(extension, name);
                writeExtraFields(extraFields, particles, extra.id(), count);
            }
        }

        /// Writes one contact batch using the active host range and the ON-DEM normal force sign.
        /// @tparam t_contact Contact type stored in this batch.
        template <class t_contact>
        void writeContacts(const HostDeviceStorage<t_contact>& contacts, const OutputFields<t_contact>& extraFields,
                           hid_t interactions, const char* name, std::size_t count,
                           Bond::PairType pairType)
        {
            const auto group = createGroup(interactions, name);
            writeInteractionHeader(contacts, group.id(), count, pairType);
            writeColumn(group.id(), "contact_point", count, [&](std::size_t rowIndex)
            {
                return contacts.host(rowIndex).point();
            });
            writeColumn(group.id(), "normal", count, [&](std::size_t rowIndex)
            {
                return contacts.host(rowIndex).normal();
            });
            writeColumn(group.id(), "normal_force", count, [&](std::size_t rowIndex)
            {
                const auto& contact = contacts.host(rowIndex);
                return -dot(contact.force(), contact.normal());
            });
            writeExtraFields(extraFields, contacts, group.id(), count);
        }

        /// Writes the last evaluated world point, normal and damage for a bond batch.
        void writeBonds(const BondStorage& bonds, const OutputFields<Bond>& extraFields,
                        hid_t interactions, const char* name, Bond::PairType pairType)
        {
            const auto group = createGroup(interactions, name);
            const std::size_t count = bonds.size();
            writeInteractionHeader(bonds, group.id(), count, pairType);
            writeColumn(group.id(), "bond_point", count, [&](std::size_t rowIndex)
            {
                return bonds.host(rowIndex).point();
            });
            writeColumn(group.id(), "normal", count, [&](std::size_t rowIndex)
            {
                return bonds.host(rowIndex).normal();
            });
            writeColumn(group.id(), "damage_factor", count, [&](std::size_t rowIndex)
            {
                return bonds.host(rowIndex).damageFactor();
            });
            writeExtraFields(extraFields, bonds, group.id(), count);
        }
    } // namespace outputDetail

    void writeGeometryLibrary(const std::filesystem::path& path, const GeometryStorage& geometries)
    {
        using namespace outputDetail;
        writeFile(path, [&](hid_t file)
        {
            const auto vtk = createGroup(file, "VTKHDF");
            writeVtkType(vtk.id(), "MultiBlockDataSet");
            const auto assembly = createGroup(vtk.id(), "Assembly");
            for (std::size_t geometryIndex = 0; geometryIndex < geometries.size(); ++geometryIndex)
            {
                const std::size_t pointCount = geometries.surfaceNodeCount(geometryIndex);
                const auto block = createPolyData(
                    "geometry_" + std::to_string(geometryIndex), vtk.id(), assembly.id(), pointCount);
                writeColumn(block.id(), "Points", pointCount, [&](std::size_t rowIndex)
                {
                    return geometries.surfaceNode(geometryIndex, rowIndex).localPosition();
                });
                std::vector<std::int64_t> triangles;
                const std::size_t triangleCount = geometries.surfaceTriangleCount(geometryIndex);
                triangles.reserve(3 * triangleCount);
                for (std::size_t rowIndex = 0; rowIndex < triangleCount; ++rowIndex)
                {
                    const auto& indices = geometries.surfaceTriangle(geometryIndex, rowIndex).nodeIndices();
                    triangles.insert(triangles.end(), std::begin(indices), std::end(indices));
                }
                writePolyDataCells(triangles, block.id(), pointCount);
            }
        });
    }

    void writeAnimationFrame(
        const std::filesystem::path& path,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const SphereRelatedInteractionStorage& sphereSphere,
        const SphereRelatedInteractionStorage& sphereLevelSet,
        const LevelSetInteractionStorage& levelSetLevelSet,
        std::size_t stepIndex,
        Real time,
        Real timeStep,
        const AnimationOutputFields& extraFields)
    {
        using namespace outputDetail;
        writeFile(path, [&](hid_t file)
        {
            const auto vtk = createGroup(file, "VTKHDF");
            writeVtkType(vtk.id(), "MultiBlockDataSet");
            const auto assembly = createGroup(vtk.id(), "Assembly");
            const auto extension = createGroup(file, "fundem_gamma");
            writeTextAttribute(extension.id(), "geometry_library", "geometry.vtkhdf");
            const auto extraParticles = createGroup(extension.id(), "particle_fields");
            writeParticles(spheres, extraFields.spheres_, vtk.id(), assembly.id(), extraParticles.id(), "spheres");
            writeParticles(levelSetParticles, extraFields.levelSetParticles_, vtk.id(), assembly.id(),
                           extraParticles.id(), "level_sets");

            const auto ondem = createGroup(file, "ONDEM");
            const auto scene = createGroup(ondem.id(), "Scene");
            const DataSpace scalar{H5Screate(H5S_SCALAR)};
            const auto iteration = static_cast<std::int64_t>(stepIndex);
            writeAttribute(scene.id(), "iteration", H5T_STD_I64LE, H5T_NATIVE_INT64, &iteration, scalar.id());
            const double sceneTime = time;
            const double sceneTimeStep = timeStep;
            writeAttribute(scene.id(), "time", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, &sceneTime, scalar.id());
            writeAttribute(scene.id(), "timestep", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, &sceneTimeStep, scalar.id());
            writeNames(std::array<const char*, 2>{"spheres", "level_sets"}, scene.id(), "display_group_names");
            writeNames(std::array<const char*, 2>{"sphere", "other"}, scene.id(), "shape_names");
            writeNames(std::array<const char*, 3>{"second", "meter", "kilogram"}, scene.id(), "units");

            const auto interactions = createGroup(ondem.id(), "Interactions");
            writeContacts(sphereSphere.contacts(), extraFields.sphereRelatedContacts_, interactions.id(),
                          "sphere_sphere_contact", sphereSphere.contactCount(),
                          Bond::PairType::SphereSphere);
            writeContacts(sphereLevelSet.contacts(), extraFields.sphereRelatedContacts_, interactions.id(),
                          "sphere_level_set_contact", sphereLevelSet.contactCount(),
                          Bond::PairType::SphereLevelSet);
            writeContacts(levelSetLevelSet.contacts(), extraFields.levelSetContacts_, interactions.id(),
                          "level_set_level_set_contact", levelSetLevelSet.contactCount(),
                          Bond::PairType::LevelSetLevelSet);
            writeBonds(sphereSphere.bonds(), extraFields.bonds_, interactions.id(),
                       "sphere_sphere_bond", Bond::PairType::SphereSphere);
            writeBonds(sphereLevelSet.bonds(), extraFields.bonds_, interactions.id(),
                       "sphere_level_set_bond", Bond::PairType::SphereLevelSet);
            writeBonds(levelSetLevelSet.bonds(), extraFields.bonds_, interactions.id(),
                       "level_set_level_set_bond", Bond::PairType::LevelSetLevelSet);
        });
    }
} // namespace fundem
