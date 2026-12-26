/// @file Hdf5IO.h
#pragma once

#include "math/FixedArray.h"
#include "math/Mat3.h"
#include "math/Quaternion.h"

#include <hdf5.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace fundem
{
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

        /// Reports an unreadable field by name.
        inline void checkRead(herr_t status, const char* name)
        {
            if (status < 0)
            {
                throw std::runtime_error(std::string("Cannot read fast-start value: ") + name);
            }
        }

        /// Returns the in-memory HDF5 representation of a packed scalar.
        /// @tparam t_scalar A double or signed 64-bit integer.
        template <class t_scalar>
        hid_t nativeType()
        {
            static_assert(std::is_same_v<t_scalar, double> || std::is_same_v<t_scalar, std::int64_t>);
            return std::is_same_v<t_scalar, double> ? H5T_NATIVE_DOUBLE : H5T_NATIVE_INT64;
        }

        /// Identifies three integer indices in a geometry record or simulation setting.
        /// @tparam t_value Stored member type with cv-qualifiers removed.
        template <class t_value>
        inline constexpr bool k_isIndexTriple =
            std::is_same_v<t_value, FixedArray<int, 3>> || std::is_same_v<t_value, int[3]>;

        /// Number of consecutive file scalars per row.
        /// @tparam t_value Logical type of a DEM or SPH field.
        template <class t_value>
        inline constexpr std::size_t k_columnComponents =
            std::is_same_v<t_value, Vec3> || k_isIndexTriple<t_value> ? 3 :
            std::is_same_v<t_value, Quaternion> ? 4 : std::is_same_v<t_value, Mat3> ? 9 : 1;

        /// Packed scalar for both reading and writing the field.
        /// @tparam t_value Logical type of a DEM or SPH field.
        template <class t_value>
        using ColumnScalar = std::conditional_t<
            std::is_integral_v<t_value> || std::is_enum_v<t_value> || k_isIndexTriple<t_value>, std::int64_t, double>;

        /// Writes an integer or floating-point array, including empty arrays.
        /// @tparam t_value Native scalar type of the packed array.
        template <class t_value>
        void writeArray(hid_t group, const char* name, const t_value* values, std::size_t rowCount,
                        hsize_t componentCount = 1)
        {
            constexpr bool k_isInteger = std::is_same_v<t_value, std::int64_t>;
            static_assert(k_isInteger || std::is_same_v<t_value, double>, "Output arrays use int64 or float64.");
            const hid_t fileType = k_isInteger ? H5T_STD_I64LE : H5T_IEEE_F64LE;
            const hid_t memoryType = nativeType<t_value>();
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
            using Value = std::remove_cv_t<std::remove_reference_t<decltype(readRow(std::size_t{}))>>;
            using Scalar = ColumnScalar<Value>;
            constexpr auto k_componentCount = k_columnComponents<Value>;
            std::vector<Scalar> values;
            values.reserve(rowCount * k_componentCount);
            for (std::size_t row = 0; row < rowCount; ++row)
            {
                const auto& value = readRow(row);
                if constexpr (k_isIndexTriple<Value>)
                {
                    values.insert(values.end(), {value[0], value[1], value[2]});
                }
                else if constexpr (std::is_same_v<Value, Vec3>)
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

        /// Writes the VTKHDF type and version shared by DEM and SPH frames.
        void writeVtkType(hid_t group, const char* type);

        /// Writes VTK PolyData connectivity, using vertices for rows without triangles.
        void writePolyDataCells(const std::vector<std::int64_t>& triangles, hid_t block, std::size_t pointCount);
    } // namespace outputDetail
} // namespace fundem
