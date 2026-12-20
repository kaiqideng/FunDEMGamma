/// @file AnimationOutput.h
#pragma once

#include "geometry/storage/GeometryStorage.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "interaction/types/Contact.h"
#include "math/Mat3.h"
#include "math/Quaternion.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#if __has_include(<hdf5.h>)
#include <hdf5.h>
#endif

namespace fundem
{
    /// Selects additional output columns that read fields directly from stored host records.
    /// @tparam t_row Particle, contact or bond type supplying registered member fields.
    template <class t_row>
    class OutputFields
    {
        using Reader = std::variant<
            std::int64_t (*)(const t_row&),
            double (*)(const t_row&),
            const Vec3& (*)(const t_row&),
            const Quaternion& (*)(const t_row&),
            const Mat3& (*)(const t_row&)>;

    public:
        /// Adds a column using a registered member field and a unique dataset name within its output group.
        /// @tparam t_field Field tag that points to a stored member of this row.
        /// @param name Single HDF5 dataset name.
        /// @throws std::invalid_argument If the name is invalid or already used in that output group.
        template <class t_field>
        void add(std::string name)
        {
            if (name.empty() || name == "." || name.find('/') != std::string::npos ||
                name.find('\0') != std::string::npos)
            {
                throw std::invalid_argument("An animation field name must be a single HDF5 dataset name.");
            }
            for (const auto& column : columns_)
            {
                if (column.first == name)
                {
                    throw std::invalid_argument("Duplicate animation field name: " + name);
                }
            }
            constexpr bool k_isContact = std::is_base_of_v<Contact, t_row>;
            constexpr bool k_isBond = std::is_same_v<Bond, t_row>;
            if constexpr (k_isContact || k_isBond)
            {
                const bool isDefaultName = name == "id1" || name == "id2" || name == "normal" ||
                    (k_isContact && (name == "contact_point" || name == "normal_force")) ||
                    (k_isBond && (name == "bond_point" || name == "damage_factor"));
                if (isDefaultName)
                {
                    throw std::invalid_argument("Animation field name is reserved in this output group: " + name);
                }
            }

            using Value = std::decay_t<decltype(std::declval<const t_row&>().*t_field::k_member)>;
            if constexpr (std::is_integral_v<Value> || std::is_enum_v<Value>)
            {
                columns_.emplace_back(std::move(name), +[](const t_row& row)
                {
                    return static_cast<std::int64_t>(row.*t_field::k_member);
                });
            }
            else if constexpr (std::is_floating_point_v<Value>)
            {
                columns_.emplace_back(std::move(name), +[](const t_row& row)
                {
                    return static_cast<double>(row.*t_field::k_member);
                });
            }
            else
            {
                static_assert(std::is_same_v<Value, Vec3> || std::is_same_v<Value, Quaternion> ||
                              std::is_same_v<Value, Mat3>, "This stored member type has no output representation.");
                columns_.emplace_back(std::move(name), +[](const t_row& row) -> const Value&
                {
                    return row.*t_field::k_member;
                });
            }
        }

        /// Reports whether extra columns have been selected.
        bool empty() const noexcept
        {
            return columns_.empty();
        }

        /// Visits each dataset name and typed member reader in registration order.
        /// @tparam t_visitField Callable accepting a dataset name and a reader of a stored row.
        template <class t_visitField>
        void visit(const t_visitField& visitField) const
        {
            for (const auto& column : columns_)
            {
                std::visit([&](const auto& read)
                    {
                        visitField(column.first, read);
                    }, column.second);
            }
        }

    private:
        std::vector<std::pair<std::string, Reader>> columns_;
    };

    /// Selects the additional stored attributes to include in an animation frame.
    class AnimationOutputFields
    {
    public:
        OutputFields<Sphere> spheres_;
        OutputFields<LevelSetParticle> levelSetParticles_;
        OutputFields<SphereRelatedContact> sphereRelatedContacts_;
        OutputFields<LevelSetContact> levelSetContacts_;
        OutputFields<Bond> bonds_;
    };

#if __has_include(<hdf5.h>)
    namespace outputDetail
    {
        /// Owns an HDF5 identifier and releases it when it goes out of scope.
        /// @tparam t_close HDF5 function that closes this kind of identifier.
        template <herr_t (*t_close)(hid_t)>
        class HdfHandle
        {
        public:
            /// Takes ownership of a new identifier, or reports the failed HDF5 operation.
            explicit HdfHandle(hid_t id) : id_(id)
            {
                if (id_ < 0)
                {
                    throw std::runtime_error("Could not create an HDF5 output object.");
                }
            }

            HdfHandle(const HdfHandle&) = delete;
            HdfHandle& operator=(const HdfHandle&) = delete;

            /// Transfers ownership, for example when returning a new group.
            HdfHandle(HdfHandle&& other) noexcept : id_(std::exchange(other.id_, -1))
            {
            }

            /// Releases the owned identifier.
            ~HdfHandle()
            {
                if (id_ >= 0)
                {
                    t_close(id_);
                }
            }

            /// Borrows the identifier for an HDF5 call.
            hid_t id() const noexcept
            {
                return id_;
            }

        private:
            hid_t id_;
        };

        using File = HdfHandle<H5Fclose>;
        using Group = HdfHandle<H5Gclose>;
        using Dataset = HdfHandle<H5Dclose>;
        using DataSpace = HdfHandle<H5Sclose>;
        using DataType = HdfHandle<H5Tclose>;
        using Attribute = HdfHandle<H5Aclose>;
        using Properties = HdfHandle<H5Pclose>;

        /// Reports a failed HDF5 write or configuration operation.
        inline void checkWrite(herr_t status, std::string_view name)
        {
            if (status < 0)
            {
                throw std::runtime_error("Could not write HDF5 output: " + std::string(name));
            }
        }

        /// Creates a group in insertion order for VTK's block reader.
        inline Group createGroup(hid_t parent, const char* name)
        {
            const Properties properties{H5Pcreate(H5P_GROUP_CREATE)};
            checkWrite(H5Pset_link_creation_order(properties.id(),
                H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED), name);
            return Group{H5Gcreate2(parent, name, H5P_DEFAULT, properties.id(), H5P_DEFAULT)};
        }

        /// Writes one scalar or shaped attribute.
        inline void writeAttribute(hid_t object, const char* name, hid_t fileType, hid_t memoryType,
                                   const void* values, hid_t space)
        {
            const Attribute attribute{H5Acreate2(object, name, fileType, space, H5P_DEFAULT, H5P_DEFAULT)};
            checkWrite(H5Awrite(attribute.id(), memoryType, values), name);
        }

        /// Writes a fixed-length ASCII attribute used by the VTK header.
        inline void writeTextAttribute(hid_t object, const char* name, std::string_view value)
        {
            const DataType type{H5Tcopy(H5T_C_S1)};
            checkWrite(H5Tset_size(type.id(), value.size()), name);
            const DataSpace scalar{H5Screate(H5S_SCALAR)};
            writeAttribute(object, name, type.id(), type.id(), value.data(), scalar.id());
        }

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

        /// Writes an integer or floating-point array, including empty arrays.
        /// @tparam t_value Native scalar type of the packed array.
        template <class t_value>
        void writeArray(hid_t group, const char* name, const t_value* values, std::size_t rowCount,
                        hsize_t componentCount = 1)
        {
            constexpr bool k_isInteger = std::is_same_v<t_value, std::int64_t>;
            static_assert(k_isInteger || std::is_same_v<t_value, double>, "Output arrays use int64 or float64.");
            const hid_t fileType = k_isInteger ? H5T_STD_I64LE : H5T_IEEE_F64LE;
            const hid_t memoryType = k_isInteger ? H5T_NATIVE_INT64 : H5T_NATIVE_DOUBLE;
            const hsize_t dimensions[]{rowCount, componentCount};
            const DataSpace space{H5Screate_simple(componentCount == 1 ? 1 : 2, dimensions, nullptr)};
            const Dataset dataset{
                H5Dcreate2(group, name, fileType, space.id(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)};
            if (rowCount != 0)
            {
                checkWrite(H5Dwrite(dataset.id(), memoryType, H5S_ALL, H5S_ALL, H5P_DEFAULT, values), name);
            }
        }

        /// Reads one value per row, packing vectors, quaternions and matrices in file component order.
        /// @tparam t_readRow Callable that returns the output value for a row index.
        template <class t_readRow>
        void writeColumn(hid_t group, const char* name, std::size_t rowCount, t_readRow readRow)
        {
            using Value = std::decay_t<decltype(readRow(std::size_t{}))>;
            constexpr bool k_isInteger = std::is_integral_v<Value> || std::is_enum_v<Value>;
            constexpr hsize_t k_componentCount =
                std::is_same_v<Value, Vec3> ? 3 : std::is_same_v<Value, Quaternion> ? 4 : std::is_same_v<Value, Mat3> ? 9 : 1;
            using Scalar = std::conditional_t<k_isInteger, std::int64_t, double>;
            std::vector<Scalar> values;
            values.reserve(rowCount * k_componentCount);
            for (std::size_t row = 0; row < rowCount; ++row)
            {
                const auto& value = readRow(row);
                if constexpr (std::is_same_v<Value, Vec3>)
                {
                    values.insert(values.end(), {value.x, value.y, value.z});
                }
                else if constexpr (std::is_same_v<Value, Quaternion>)
                {
                    values.insert(values.end(), {value.w, value.x, value.y, value.z});
                }
                else if constexpr (std::is_same_v<Value, Mat3>)
                {
                    for (std::size_t component = 0; component < k_componentCount; ++component)
                    {
                        values.push_back(value(component / 3, component % 3));
                    }
                }
                else
                {
                    values.push_back(static_cast<Scalar>(value));
                }
            }
            writeArray(group, name, values.data(), rowCount, k_componentCount);
            if constexpr (std::is_same_v<Value, Quaternion>)
            {
                const Dataset dataset{H5Dopen2(group, name, H5P_DEFAULT)};
                writeTextAttribute(dataset.id(), "order", "wxyz");
            }
        }

        /// Creates a complete file and publishes it after all datasets have been written.
        /// @tparam t_write Callable that writes datasets into the newly created file.
        template <class t_write>
        void writeFile(const std::filesystem::path& path, t_write write)
        {
            if (!path.parent_path().empty())
            {
                std::filesystem::create_directories(path.parent_path());
            }
            auto temporaryPath = path;
            temporaryPath += ".tmp";
            const hid_t fileId = H5Fcreate(temporaryPath.string().c_str(), H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT);
            try
            {
                {
                    const File file{fileId};
                    write(file.id());
                    checkWrite(H5Fflush(file.id(), H5F_SCOPE_LOCAL), path.string());
                }
                std::filesystem::rename(temporaryPath, path);
            }
            catch (...)
            {
                if (fileId >= 0)
                {
                    std::error_code error;
                    std::filesystem::remove(temporaryPath, error);
                }
                throw;
            }
        }

        /// Writes a VTKHDF type and version on a dataset group.
        inline void writeVtkType(hid_t group, const char* type)
        {
            writeTextAttribute(group, "Type", type);
            const hsize_t length = 2;
            const DataSpace space{H5Screate_simple(1, &length, nullptr)};
            const std::int64_t version[]{2, 5};
            writeAttribute(group, "Version", H5T_STD_I64LE, H5T_NATIVE_INT64, version, space.id());
        }

        /// Creates a display block and links it into the VTK assembly.
        inline Group createPolyData(const std::string& name, hid_t vtk, hid_t assembly, std::size_t pointCount)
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
        inline void writeVtkCells(const std::vector<std::int64_t>& connectivity,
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
        inline void writePolyDataCells(const std::vector<std::int64_t>& triangles, hid_t block, std::size_t pointCount)
        {
            std::vector<std::int64_t> vertices(triangles.empty() ? pointCount : 0);
            std::iota(vertices.begin(), vertices.end(), std::int64_t{0});
            writeVtkCells(vertices, block, "Vertices", 1);
            writeVtkCells({}, block, "Lines", 2);
            writeVtkCells(triangles, block, "Polygons", 3);
            writeVtkCells({}, block, "Strips", 3);
        }

        /// Maps particle rows to one ID space while keeping IDs stable when either table grows.
        inline std::int64_t bodyId(std::size_t row, bool isLevelSet) noexcept
        {
            return 2 * static_cast<std::int64_t>(row) + static_cast<int>(isLevelSet);
        }

        /// Writes the number of active records in an interaction group.
        inline void writeInteractionCount(hid_t group, std::size_t rowCount)
        {
            const auto count = static_cast<std::int64_t>(rowCount);
            const DataSpace scalar{H5Screate(H5S_SCALAR)};
            writeAttribute(group, "count", H5T_STD_I64LE, H5T_NATIVE_INT64, &count, scalar.id());
        }

        /// Writes endpoint IDs in normal order, from the slave toward the master.
        /// @tparam t_storage Table of contact or bond rows.
        template <class t_storage>
        void writeInteractionEndpoints(const t_storage& rows, hid_t group, std::size_t count,
                                       bool slaveIsLevelSet, bool masterIsLevelSet)
        {
            writeColumn(group, "id1", count, [&](std::size_t i)
            {
                return bodyId(rows.host(i).slaveParticleIndex(), slaveIsLevelSet);
            });
            writeColumn(group, "id2", count, [&](std::size_t i)
            {
                return bodyId(rows.host(i).masterParticleIndex(), masterIsLevelSet);
            });
        }
    } // namespace outputDetail

    namespace outputDetail
    {
        /// Writes registered extra columns through their stored member readers.
        /// @tparam t_row Particle, contact or bond type matching the host table and selected fields.
        template <class t_row>
        void writeExtraFields(const OutputFields<t_row>& fields, const HostDeviceStorage<t_row>& rows,
                              hid_t group, std::size_t count)
        {
            fields.visit([&](const std::string& name, auto read)
            {
                writeColumn(group, name.c_str(), count, [&](std::size_t i) -> decltype(auto)
                {
                    return read(rows.host(i));
                });
            });
        }

        /// Writes one body display group and its selected additional attributes.
        /// @tparam t_particle Particle type whose host positions and fields are available.
        template <class t_particle>
        void writeParticles(const HostDeviceStorage<t_particle>& particles, const OutputFields<t_particle>& extraFields,
                            hid_t vtk, hid_t assembly, hid_t extension, const char* name)
        {
            constexpr bool k_isLevelSet = std::is_same_v<t_particle, LevelSetParticle>;
            const std::size_t count = particles.size();
            const auto block = createPolyData(name, vtk, assembly, count);
            writeColumn(block.id(), "Points", count, [&](std::size_t i)
                        {
                            return particles.host(i).position();
                        });
            writePolyDataCells({}, block.id(), count);
            const auto pointData = createGroup(block.id(), "PointData");
            writeColumn(pointData.id(), "body_id", count, [](std::size_t i)
                        {
                            return bodyId(i, k_isLevelSet);
                        });
            writeColumn(pointData.id(), "shape_type", count, [](std::size_t)
                        {
                            return static_cast<int>(k_isLevelSet);
                        });
            writeColumn(pointData.id(), "velocity", count, [&](std::size_t i)
                        {
                            return particles.host(i).velocity();
                        });
            writeColumn(pointData.id(), "radius", count, [&](std::size_t i)
            {
                if constexpr (k_isLevelSet)
                {
                    return std::numeric_limits<Real>::quiet_NaN();
                }
                else
                {
                    return particles.host(i).radius();
                }
            });
            writeColumn(pointData.id(), "geometry_id", count, [&](std::size_t i)
            {
                if constexpr (k_isLevelSet)
                {
                    return particles.host(i).geometryIndex();
                }
                else
                {
                    return -1;
                }
            });
            writeColumn(pointData.id(), "orientation", count, [&](std::size_t i)
            {
                if constexpr (k_isLevelSet)
                {
                    return particles.host(i).orientation();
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
                           bool slaveIsLevelSet, bool masterIsLevelSet)
        {
            const auto group = createGroup(interactions, name);
            writeInteractionCount(group.id(), count);
            writeInteractionEndpoints(contacts, group.id(), count, slaveIsLevelSet, masterIsLevelSet);
            writeColumn(group.id(), "contact_point", count, [&](std::size_t i)
                        {
                            return contacts.host(i).point();
                        });
            writeColumn(group.id(), "normal", count, [&](std::size_t i)
                        {
                            return contacts.host(i).normal();
                        });
            writeColumn(group.id(), "normal_force", count, [&](std::size_t i)
            {
                const auto& contact = contacts.host(i);
                return -dot(contact.force(), contact.normal());
            });
            writeExtraFields(extraFields, contacts, group.id(), count);
        }

        /// Writes the last evaluated world point, normal and damage for a bond batch.
        inline void writeBonds(const BondStorage& bonds, const OutputFields<Bond>& extraFields,
                               hid_t interactions, const char* name, Bond::PairType pairType)
        {
            const auto group = createGroup(interactions, name);
            const std::size_t count = bonds.size();
            writeInteractionCount(group.id(), count);
            writeInteractionEndpoints(bonds, group.id(), count, pairType != Bond::PairType::SphereSphere,
                                      pairType == Bond::PairType::LevelSetLevelSet);
            writeColumn(group.id(), "bond_point", count, [&](std::size_t i)
                        {
                            return bonds.host(i).point();
                        });
            writeColumn(group.id(), "normal", count, [&](std::size_t i)
                        {
                            return bonds.host(i).normal();
                        });
            writeColumn(group.id(), "damage_factor", count, [&](std::size_t i)
                        {
                            return bonds.host(i).damageFactor();
                        });
            writeExtraFields(extraFields, bonds, group.id(), count);
        }
    } // namespace outputDetail

    /// Writes all shared level-set surface meshes in their geometry frames as a VTKHDF geometry library.
    /// Use geometry.vtkhdf beside the animation frames. A rewritten library retains the geometry row IDs.
    inline void writeGeometryLibrary(const std::filesystem::path& path, const GeometryStorage& geometries)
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
                const auto block = createPolyData("geometry_" + std::to_string(geometryIndex), vtk.id(), assembly.id(), pointCount);
                writeColumn(block.id(), "Points", pointCount, [&](std::size_t i)
                {
                    return geometries.surfaceNode(geometryIndex, i).localPosition();
                });
                std::vector<std::int64_t> triangles;
                const std::size_t triangleCount = geometries.surfaceTriangleCount(geometryIndex);
                triangles.reserve(3 * triangleCount);
                for (std::size_t i = 0; i < triangleCount; ++i)
                {
                    const auto& indices = geometries.surfaceTriangle(geometryIndex, i).nodeIndices();
                    triangles.insert(triangles.end(), std::begin(indices), std::end(indices));
                }
                writePolyDataCells(triangles, block.id(), pointCount);
            }
        });
    }

    /// Writes one ON-DEM-style animation frame from the current host particle and interaction rows.
    /// Call with synchronized host data and a geometry.vtkhdf library in the same directory for level sets.
    inline void writeAnimationFrame(
        const std::filesystem::path& path,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const SphereRelatedInteractionStorage& sphereSphere,
        const SphereRelatedInteractionStorage& sphereLevelSet,
        const LevelSetInteractionStorage& levelSetLevelSet,
        std::size_t stepIndex,
        Real time,
        Real timeStep,
        AnimationOutputFields extraFields = {})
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
            writeParticles(levelSetParticles,
                           extraFields.levelSetParticles_,
                           vtk.id(),
                           assembly.id(),
                           extraParticles.id(),
                           "level_sets");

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
                          "sphere_sphere_contact", sphereSphere.contactCount(), false, false);
            writeContacts(sphereLevelSet.contacts(), extraFields.sphereRelatedContacts_, interactions.id(),
                          "sphere_level_set_contact", sphereLevelSet.contactCount(), true, false);
            writeContacts(levelSetLevelSet.contacts(), extraFields.levelSetContacts_, interactions.id(),
                          "level_set_level_set_contact", levelSetLevelSet.contactCount(), true, true);
            writeBonds(sphereSphere.bonds(), extraFields.bonds_, interactions.id(),
                       "sphere_sphere_bond", Bond::PairType::SphereSphere);
            writeBonds(sphereLevelSet.bonds(), extraFields.bonds_, interactions.id(),
                       "sphere_level_set_bond", Bond::PairType::SphereLevelSet);
            writeBonds(levelSetLevelSet.bonds(), extraFields.bonds_, interactions.id(),
                       "level_set_level_set_bond", Bond::PairType::LevelSetLevelSet);
        });
    }
#endif
} // namespace fundem
