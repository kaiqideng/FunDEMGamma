/// @file HostDeviceStorage.h
#pragma once

#include "DeviceLayout.h"

#if FUNDEMGAMMA_HAS_CUDA
#include "CudaStatus.h"

#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace fundem
{
    /// Owns host rows and one GPU array per registered member.
    /// The first nonempty upload or device allocation binds the storage to the caller's current GPU.
    /// Pass the owning device's stream to transfers and device row changes. They complete before return.
    /// Order access from other streams explicitly. Finish all kernels using borrowed views before destruction.
    /// @tparam t_hostRow Host record whose registered members can be copied to device storage.
    /// @tparam t_layout DeviceLayout listing the members that have device columns.
    template <class t_hostRow, class t_layout = typename t_hostRow::Layout>
    class HostDeviceStorage;

    /// Implements host rows and device columns for an ordered list of registered fields.
    /// @tparam t_hostRow Host record owning the members referenced by the field tags.
    /// @tparam t_fields Unique tags for writable, device-transferable members of the record or its bases.
    template <class t_hostRow, class... t_fields>
    class HostDeviceStorage<t_hostRow, DeviceLayout<t_fields...>>
    {
        static_assert(sizeof(DeviceLayout<t_fields...>) > 0, "The field layout must be valid.");
        static_assert(sizeof...(t_fields) > 0, "Register at least one device field.");
        static_assert((std::is_invocable_v<decltype(t_fields::k_member), t_hostRow&> && ...),
                      "Each member must belong to the host type or one of its bases.");

        /// Gets the declared value type of a field without its access reference.
        /// @tparam t_field Field tag identifying a host row member.
        template <class t_field>
        using Value = std::remove_reference_t<decltype(std::declval<t_hostRow&>().*t_field::k_member)>;

        // Registered values must have a device-usable representation, including any nested members.
        /// Reports whether a field value has the representation required for device transfers.
        /// @tparam t_fieldValue Type of one element in a device column.
        template <class t_fieldValue>
        static constexpr bool k_transferable = std::is_trivially_copyable_v<t_fieldValue> &&
            !std::is_const_v<t_fieldValue> && !std::is_volatile_v<t_fieldValue> &&
            !std::is_pointer_v<std::remove_all_extents_t<t_fieldValue>>;

        static_assert((k_transferable<Value<t_fields>> && ...), "Fields must be writable, transferable values.");

#if FUNDEMGAMMA_HAS_CUDA
        /// Points to one field array on the owning GPU.
        /// @tparam t_field Field tag identifying the borrowed column.
        /// @tparam t_readOnly Whether the view exposes the elements through a const pointer.
        template <class t_field, bool t_readOnly = false>
        class Column
        {
        public:
            using Element = std::conditional_t<t_readOnly, const Value<t_field>, Value<t_field>>;

            Element* data{};  ///< Null until device memory is allocated.
        };

        /// Tracks the device allocation and availability of one field.
        /// @tparam t_field Field tag identifying this storage-owned device column.
        template <class t_field>
        class StoredColumn : public Column<t_field>
        {
        public:
            std::size_t capacity{};  ///< Number of allocated field elements on the device.
            bool ready{};  ///< True after the corresponding upload completes.
        };
#endif

    public:
        /// Borrows read-only host rows without exposing device columns or transfers.
        class ConstHostView
        {
        public:
            /// Borrows rows from a storage that must outlive this view.
            explicit ConstHostView(const HostDeviceStorage& storage) noexcept : storage_(storage)
            {
            }

            /// Returns the number of host rows.
            std::size_t size() const noexcept
            {
                return storage_.size();
            }

            /// Reads a host row by index.
            const t_hostRow& host(std::size_t objectIndex) const
            {
                return storage_.host(objectIndex);
            }

        private:
            const HostDeviceStorage& storage_;
        };

        /// Borrows the current host rows for read-only access.
        ConstHostView hostView() const noexcept
        {
            return ConstHostView{*this};
        }

#if FUNDEMGAMMA_HAS_CUDA
        /// Borrows one object index and its field view for use within a kernel.
        /// @tparam t_fieldView Device view supplying the borrowed pointers. It must outlive this row.
        template <class t_fieldView>
        class FieldRow
        {
        public:
            const t_fieldView& view;  ///< Borrowed view supplying the device field pointers.
            std::size_t objectIndex;  ///< Row shared by all selected fields.

            /// Accesses a selected field at the borrowed row index.
            /// @tparam t_field Field tag included in the borrowed view.
            template <class t_field>
            __device__ decltype(auto) get() const
            {
                return view.template get<t_field>(objectIndex);
            }
        };

        /// Borrowed pointers to the selected fields on the owning GPU. Pass by value to a kernel.
        /// Row edits, another upload or storage destruction can invalidate the borrowed device pointers.
        /// @tparam t_readOnly Whether access through every column is read-only.
        /// @tparam t_selectedFields Field tags included in this device view.
        template <bool t_readOnly, class... t_selectedFields>
        class DeviceFieldView : public Column<t_selectedFields, t_readOnly>...
        {
        public:
            std::size_t size{};  ///< Number of objects accessible through this view.

            /// Borrows this view at objectIndex. The view must outlive the row.
            __device__ FieldRow<DeviceFieldView> row(std::size_t objectIndex) const &
            {
                return {*this, objectIndex};
            }
            /// Prevents a row from borrowing a temporary view.
            __device__ FieldRow<DeviceFieldView> row(std::size_t) const && = delete;

            /// Borrows the selected column's device pointer, including for stream operations on the host.
            /// @tparam t_field Field tag included in this view.
            template <class t_field>
            __host__ __device__ typename Column<t_field, t_readOnly>::Element* fieldData() const noexcept
            {
                return static_cast<const Column<t_field, t_readOnly>&>(*this).data;
            }

            /// Accesses the registered field of the object at objectIndex, which must be less than size.
            /// @tparam t_field Field tag included in this view.
            template <class t_field>
            __device__ typename Column<t_field, t_readOnly>::Element& get(std::size_t objectIndex) const
            {
                return fieldData<t_field>()[objectIndex];
            }
        };

        /// Names the writable view for selected device fields.
        /// @tparam t_selectedFields Tags of columns exposed by the view.
        template <class... t_selectedFields>
        using FieldView = DeviceFieldView<false, t_selectedFields...>;

        /// Names the read-only view for selected device fields.
        /// @tparam t_selectedFields Tags of columns exposed by the view.
        template <class... t_selectedFields>
        using ConstFieldView = DeviceFieldView<true, t_selectedFields...>;

        using DeviceView = FieldView<t_fields...>;

        /// Borrowed read-only access to all uploaded device columns.
        class ConstDeviceView : private DeviceView
        {
        public:
            using DeviceView::size;

            /// Borrows the uploaded field pointers for read-only access.
            explicit ConstDeviceView(const DeviceView& fields) noexcept : DeviceView(fields)
            {
            }

            /// Borrows this view at objectIndex. The view must outlive the row.
            __device__ FieldRow<ConstDeviceView> row(std::size_t objectIndex) const &
            {
                return {*this, objectIndex};
            }
            /// Prevents a row from borrowing a temporary read-only view.
            __device__ FieldRow<ConstDeviceView> row(std::size_t) const && = delete;

            /// Reads the field at objectIndex, which must be less than size.
            /// @tparam t_field Field tag registered in the complete device layout.
            template <class t_field>
            __device__ const Value<t_field>& get(std::size_t objectIndex) const
            {
                return DeviceView::template get<t_field>(objectIndex);
            }
        };

        // CUDA stream operations
        /// Replaces the device row layout with all current host rows and fields.
        void upload(cudaStream_t stream)
        {
            uploadAllRows(size(), stream);
        }

        /// Copies the selected columns for the common prefix of the host and device rows.
        /// @tparam t_selectedFields Registered field tags to copy to the device.
        /// @param stream Stream on the owning GPU. Copies complete before return.
        template <class... t_selectedFields>
        void upload(cudaStream_t stream)
        {
            validateSelection<t_selectedFields...>();
            requireAlignedLayout();
            const std::size_t commonRows = std::min(size(), deviceRowCount_);
            bindUploadDevice(commonRows, stream);
            uploadFields<t_selectedFields...>(commonRows, stream);
        }

        /// Reads every field in the registered layout from the GPU.
        void download(cudaStream_t stream)
        {
            download<t_fields...>(stream);
        }

        /// Reads the selected device columns and resizes the host table after all reads succeed.
        /// @tparam t_selectedFields Registered field tags to copy to the host.
        /// @param stream Stream on the owning GPU. Host rows receive the fields before return.
        template <class... t_selectedFields>
        void download(cudaStream_t stream)
        {
            device<t_selectedFields...>();
            if (deviceRowCount_ == 0)
            {
                objects_.clear();
                return;
            }
            currentStreamDevice(stream);
            auto hostColumnBuffers = std::make_tuple(allocateDownloadBuffer<t_selectedFields>()...);
            completeOnStream([&]
            {
                std::apply([&](const auto&... buffers)
                {
                    (readColumn<t_selectedFields>(buffers.get(), 0, deviceRowCount_, stream), ...);
                }, hostColumnBuffers);
            }, stream);
            objects_.resize(deviceRowCount_);
            std::apply([&](const auto&... fieldBuffers)
                {
                    (unpack<t_selectedFields>(fieldBuffers.get()), ...);
                },
                       hostColumnBuffers);
        }

        /// Ensures at least minimumRows writable device rows, preserving previous device values.
        /// Uploads a pending host layout first. Newly exposed device rows use the host type's defaults.
        /// Growth can invalidate borrowed device views. Host rows are materialized on download.
        void ensureDeviceRows(std::size_t minimumRows, cudaStream_t stream)
        {
            if (requiresFullUpload_)
            {
                upload(stream);
            }
            if (device().size >= minimumRows)
            {
                return;
            }
            deviceId_ = currentStreamDevice(stream);
            const t_hostRow defaultRow{};
            completeOnStream([&]
            {
                (growDeviceColumn<t_fields>(defaultRow, minimumRows, stream), ...);
            }, stream);
            deviceRowCount_ = minimumRows;
        }

        /// Sets the logical device row count, retaining capacity on shrink. Host rows change on download.
        /// Rows exposed by a later growth start with the host type's defaults.
        void resizeDeviceRows(std::size_t rowCount, cudaStream_t stream)
        {
            ensureDeviceRows(rowCount, stream);
            deviceRowCount_ = rowCount;
        }

        /// Resizes both tables, retaining each side's prefix and defaulting its new rows.
        /// A pending host layout supplies the contents of all columns on the device.
        void resizeRows(std::size_t rowCount, cudaStream_t stream)
        {
            const std::size_t previousHostRowCount = size();
            if (rowCount > previousHostRowCount)
            {
                objects_.resize(rowCount);
            }
            try
            {
                if (requiresFullUpload_)
                {
                    uploadAllRows(rowCount, stream);
                }
                else
                {
                    resizeDeviceRows(rowCount, stream);
                }
            }
            catch (...)
            {
                if (rowCount > previousHostRowCount)
                {
                    objects_.resize(previousHostRowCount);
                }
                throw;
            }
            if (rowCount < previousHostRowCount)
            {
                objects_.resize(rowCount);
            }
        }

        /// Compares registered fields in rows present on both sides, including after host row edits.
        bool hasMatchingCommonRows(cudaStream_t stream) const
        {
            const std::size_t commonRows = std::min(size(), deviceRowCount_);
            if (commonRows == 0)
            {
                return true;
            }
            requireAvailableColumns<t_fields...>();
            currentStreamDevice(stream);
            return (isColumnEqualToHost<t_fields>(commonRows, stream) && ...);
        }

#endif

        // Storage lifecycle and access
        /// Creates host rows and defers GPU allocation until the first full upload.
        explicit HostDeviceStorage(std::size_t objectCount = 0) : objects_(objectCount)
        {
        }

        /// Disallows copying an owner of device allocations.
        HostDeviceStorage(const HostDeviceStorage&) = delete;
        /// Disallows replacing owned allocations by copy assignment.
        HostDeviceStorage& operator=(const HostDeviceStorage&) = delete;

#if FUNDEMGAMMA_HAS_CUDA
        /// Releases allocated field arrays on their owning GPU and restores the caller's device.
        ~HostDeviceStorage()
        {
            if (deviceId_ < 0)
            {
                return;
            }
            int previousDeviceId = -1;
            if (cudaGetDevice(&previousDeviceId) != cudaSuccess)
            {
                return;
            }
            if (previousDeviceId != deviceId_ && cudaSetDevice(deviceId_) != cudaSuccess)
            {
                return;
            }
            // The stream used by a caller may already have been destroyed.
            const auto releaseColumn = [](void* columnData)
            {
                if (columnData != nullptr)
                {
                    cudaFreeAsync(columnData, cudaStreamPerThread);
                }
            };
            (releaseColumn(std::get<StoredColumn<t_fields>>(columns_).data), ...);
            cudaStreamSynchronize(cudaStreamPerThread);
            if (previousDeviceId != deviceId_)
            {
                cudaSetDevice(previousDeviceId);
            }
        }

#endif

        /// Returns a writable host row by index. Host layout changes can invalidate the reference.
        t_hostRow& host(std::size_t objectIndex)
        {
            return objects_.at(objectIndex);
        }
        /// Returns a read-only host row by index. Host layout changes can invalidate the reference.
        const t_hostRow& host(std::size_t objectIndex) const
        {
            return objects_.at(objectIndex);
        }

        /// Accesses a host member directly by its field tag.
        /// @tparam t_field Field tag identifying the accessed member.
        template <class t_field>
        Value<t_field>& host(std::size_t objectIndex)
        {
            return host(objectIndex).*t_field::k_member;
        }

        /// Accesses a read-only host member directly by its field tag.
        /// @tparam t_field Field tag identifying the accessed member.
        template <class t_field>
        const Value<t_field>& host(std::size_t objectIndex) const
        {
            return host(objectIndex).*t_field::k_member;
        }

        /// Appends a host object and requires a full upload before further device access.
        /// @return Index of the appended object.
        std::size_t add(const t_hostRow& object)
        {
            objects_.push_back(object);
#if FUNDEMGAMMA_HAS_CUDA
            requiresFullUpload_ = true;
#endif
            return objects_.size() - 1;
        }

        /// Removes a host row and shifts subsequent indices down by one.
        /// Throws std::out_of_range for an invalid index, preserving the row layout.
        void removeAt(std::size_t objectIndex)
        {
            if (objectIndex >= size())
            {
                throw std::out_of_range("Host object index is outside the storage.");
            }
#if FUNDEMGAMMA_HAS_CUDA
            requiresFullUpload_ = true;
#endif
            objects_.erase(objects_.begin() + objectIndex);
        }

        /// Reserves host capacity without editing the row layout or transferring device data.
        /// Host references are invalidated if the allocation grows.
        void reserveHost(std::size_t minimumCapacity)
        {
            const std::size_t currentCapacity = objects_.capacity();
            if (minimumCapacity <= currentCapacity)
            {
                return;
            }
            const std::size_t maxCapacity = objects_.max_size();
            const std::size_t grownCapacity = currentCapacity <= maxCapacity / 2 ? 2 * currentCapacity : maxCapacity;
            objects_.reserve(std::max(minimumCapacity, grownCapacity));
        }

        /// Resizes host rows, retaining the common prefix. Changed row counts require a full upload.
        void resizeHost(std::size_t objectCount)
        {
            if (objectCount != objects_.size())
            {
                objects_.resize(objectCount);
#if FUNDEMGAMMA_HAS_CUDA
                requiresFullUpload_ = true;
#endif
            }
        }

        /// Exchanges the host rows and their capacity with a caller-owned buffer. Requires a full upload.
        /// @param[in,out] rows New host layout on entry, previous layout on return.
        void swapHostRows(std::vector<t_hostRow>& rows) noexcept
        {
            objects_.swap(rows);
#if FUNDEMGAMMA_HAS_CUDA
            requiresFullUpload_ = true;
#endif
        }

        /// Replaces the host layout in one commit. Old device allocations may be reused by the next full upload.
        void replaceHostRows(std::vector<t_hostRow>&& rows) noexcept
        {
            swapHostRows(rows);
        }

#if FUNDEMGAMMA_HAS_CUDA
        /// Requires a full upload after an in-place replacement of the host rows.
        void invalidateDeviceRows() noexcept
        {
            requiresFullUpload_ = true;
        }

#endif

        /// Returns the current number of host rows.
        std::size_t size() const
        {
            return objects_.size();
        }
        /// Returns the allocated row capacity on the host.
        std::size_t hostCapacity() const noexcept
        {
            return objects_.capacity();
        }

        /// Reports whether resizing to rowCount can retain every current row.
        bool canGrowTo(std::size_t rowCount) const noexcept
        {
#if FUNDEMGAMMA_HAS_CUDA
            return objects_.size() <= rowCount && deviceRowCount_ <= rowCount;
#else
            return objects_.size() <= rowCount;
#endif
        }

#if FUNDEMGAMMA_HAS_CUDA
        /// Returns the full view once all registered fields have been uploaded.
        DeviceView device()
        {
            return device<t_fields...>();
        }

        /// Returns a read-only view of every uploaded field.
        ConstDeviceView device() const
        {
            return readOnlyDevice();
        }

        /// Returns a view of just the requested, uploaded columns. Launch on the owning GPU.
        /// Finish using the view before a row edit, another upload or destruction of the storage.
        /// @tparam t_selectedFields Unique registered field tags included in the writable view.
        template <class... t_selectedFields>
        FieldView<t_selectedFields...> device()
        {
            return deviceFieldView<false, t_selectedFields...>();
        }

        /// Returns read-only pointers to the requested, uploaded columns.
        /// @tparam t_selectedFields Unique registered field tags included in the read-only view.
        template <class... t_selectedFields>
        ConstFieldView<t_selectedFields...> device() const
        {
            return deviceFieldView<true, t_selectedFields...>();
        }

        /// Returns a read-only view after the current row layout has been uploaded.
        ConstDeviceView readOnlyDevice() const
        {
            return ConstDeviceView(deviceFieldView<false, t_fields...>());
        }
#endif

    private:
#if FUNDEMGAMMA_HAS_CUDA
        /// Replaces the full device layout and publishes the new device size only after the upload succeeds.
        /// @param stream Stream that orders the copies and completes them before return.
        void uploadAllRows(std::size_t rowCount, cudaStream_t stream)
        {
            bindUploadDevice(rowCount, stream);
            requiresFullUpload_ = true;
            uploadFields<t_fields...>(rowCount, stream);
            deviceRowCount_ = rowCount;
            requiresFullUpload_ = false;
        }

        /// Validates the stream and owning GPU before invalidating any current device rows.
        void bindUploadDevice(std::size_t rowCount, cudaStream_t stream)
        {
            if (deviceId_ >= 0 || rowCount > 0)
            {
                const int currentDeviceId = currentStreamDevice(stream);
                if (deviceId_ >= 0 && currentDeviceId != deviceId_)
                {
                    throw std::logic_error("Select the GPU that owns this storage before uploading.");
                }
                deviceId_ = currentDeviceId;
            }
        }

        /// Uploads the requested columns and marks them ready once all copies finish.
        /// @tparam t_selectedFields Registered field tags to upload.
        template <class... t_selectedFields>
        void uploadFields(std::size_t rowCount, cudaStream_t stream)
        {
            if (rowCount > 0)
            {
                ((std::get<StoredColumn<t_selectedFields>>(columns_).ready = false), ...);
                completeOnStream([&]
                    {
                        (uploadColumn<t_selectedFields>(rowCount, stream), ...);
                    }, stream);
            }
            ((std::get<StoredColumn<t_selectedFields>>(columns_).ready = true), ...);
        }

        /// Packs a strided host member into its contiguous device column.
        /// @tparam t_field Field tag for the member to copy.
        /// @param stream Stream that orders allocation and copy work. The caller waits before changing host rows.
        template <class t_field>
        void uploadColumn(std::size_t rowCount, cudaStream_t stream)
        {
            constexpr std::size_t k_fieldSizeBytes = sizeof(Value<t_field>);
            // Adjacent instances of the same member are one host object apart.
            const auto* firstHostField = std::addressof(objects_.front().*t_field::k_member);
            writeDeviceColumn<t_field>(rowCount, [&](Value<t_field>* destination)
            {
                throwOnCudaError(cudaMemcpy2DAsync(
                    destination, k_fieldSizeBytes, firstHostField, sizeof(t_hostRow),
                    k_fieldSizeBytes, rowCount, cudaMemcpyHostToDevice, stream));
            }, stream);
        }

        /// Copies a contiguous device column range into caller-owned host memory.
        /// @tparam t_field Field tag of the requested column.
        /// @param stream Stream that orders the copy. The host buffer is ready after the stream completes it.
        template <class t_field>
        void readColumn(void* hostColumnBuffer, std::size_t firstRow, std::size_t rowCount, cudaStream_t stream) const
        {
            const auto* deviceFieldValues = std::get<StoredColumn<t_field>>(columns_).data + firstRow;
            throwOnCudaError(cudaMemcpyAsync(
                hostColumnBuffer, deviceFieldValues, rowCount * sizeof(Value<t_field>),
                cudaMemcpyDeviceToHost, stream));
        }

        /// Preserves existing device elements and initializes newly exposed column rows.
        /// @tparam t_field Field tag identifying the column to grow.
        /// @param stream Stream that orders column growth and initialization. The caller waits before releasing the default row.
        template <class t_field>
        void growDeviceColumn(const t_hostRow& defaultRow, std::size_t minimumRows, cudaStream_t stream)
        {
            const auto* previousData = std::get<StoredColumn<t_field>>(columns_).data;
            writeDeviceColumn<t_field>(minimumRows, [&](Value<t_field>* destination)
            {
                if (destination != previousData && deviceRowCount_ > 0)
                {
                    throwOnCudaError(cudaMemcpyAsync(
                        destination, previousData, deviceRowCount_ * sizeof(Value<t_field>),
                        cudaMemcpyDeviceToDevice, stream));
                }
                fillDeviceRows(
                    defaultRow.*t_field::k_member, destination + deviceRowCount_, minimumRows - deviceRowCount_, stream);
            }, stream);
        }

        /// Fills new device elements by repeating one host value.
        /// @tparam t_fieldValue Type stored in each destination element.
        /// @param stream Stream for queued writes. The caller keeps the initial value alive until the writes finish.
        template <class t_fieldValue>
        static void fillDeviceRows(
            const t_fieldValue& initialValue,
            t_fieldValue* destination,
            std::size_t rowCount,
            cudaStream_t stream)
        {
            const auto* initialValueBytes = reinterpret_cast<const unsigned char*>(std::addressof(initialValue));
            if (std::all_of(initialValueBytes + 1, initialValueBytes + sizeof(t_fieldValue),
                            [&](unsigned char byte)
                            {
                                return byte == initialValueBytes[0];
                            }))
            {
                throwOnCudaError(cudaMemsetAsync(destination, initialValueBytes[0], rowCount * sizeof(t_fieldValue), stream));
                return;
            }
            // Seed once, then replicate on the device without a host buffer proportional to rowCount.
            throwOnCudaError(cudaMemcpyAsync(
                destination, std::addressof(initialValue), sizeof(t_fieldValue), cudaMemcpyHostToDevice, stream));
            std::size_t initializedRows = 1;
            while (initializedRows < rowCount)
            {
                const std::size_t copyRows = std::min(initializedRows, rowCount - initializedRows);
                throwOnCudaError(cudaMemcpyAsync(
                    destination + initializedRows, destination, copyRows * sizeof(t_fieldValue),
                    cudaMemcpyDeviceToDevice, stream));
                initializedRows += copyRows;
            }
        }

        /// Writes into an existing device column or publishes a replacement allocation after enqueueing the write.
        /// @tparam t_field Field tag identifying the destination column.
        /// @tparam t_columnWriter Callable accepting the device destination pointer and enqueueing work on the supplied stream.
        /// @param stream Stream that orders allocation, writes and release of superseded device memory.
        template <class t_field, class t_columnWriter>
        void writeDeviceColumn(std::size_t minimumRows, t_columnWriter writeColumn, cudaStream_t stream)
        {
            auto& column = std::get<StoredColumn<t_field>>(columns_);
            if (minimumRows <= column.capacity)
            {
                writeColumn(column.data);
                return;
            }

            constexpr std::size_t k_fieldSizeBytes = sizeof(Value<t_field>);
            // Every field occupies at least one byte.
            constexpr std::size_t k_maxCapacity = std::numeric_limits<std::size_t>::max() / k_fieldSizeBytes;
            if (minimumRows > k_maxCapacity)
            {
                throw std::length_error("Device field allocation exceeds the representable byte count.");
            }
            const std::size_t newCapacity = column.capacity <= k_maxCapacity / 2
                ? std::max(minimumRows, 2 * column.capacity) : minimumRows;
            Value<t_field>* newDeviceData = nullptr;
            throwOnCudaError(cudaMallocAsync(&newDeviceData, newCapacity * k_fieldSizeBytes, stream));
            const auto freeOnStream = [stream](Value<t_field>* data)
            {
                cudaFreeAsync(data, stream);
            };
            std::unique_ptr<Value<t_field>, decltype(freeOnStream)> replacement(newDeviceData, freeOnStream);
            writeColumn(replacement.get());
            if (column.data != nullptr)
            {
                throwOnCudaError(cudaFreeAsync(column.data, stream));
            }
            column.data = replacement.release();
            column.capacity = newCapacity;
        }

        /// Compares registered values, including nested built-in arrays, by element.
        template <class t_value>
        static bool equalFieldValues(const t_value& first, const t_value& second)
        {
            if constexpr (std::is_array_v<t_value>)
            {
                for (std::size_t index = 0; index < std::extent_v<t_value>; ++index)
                {
                    if (!equalFieldValues(first[index], second[index]))
                    {
                        return false;
                    }
                }
                return true;
            }
            else
            {
                return first == second;
            }
        }

        /// Compares the common host and device rows for one registered field.
        /// @tparam t_field Field tag of the column to compare. Its values must support equality.
        /// @param stream Stream used for chunked readback. Each chunk is ready before comparison.
        template <class t_field>
        bool isColumnEqualToHost(std::size_t commonRows, cudaStream_t stream) const
        {
            constexpr std::size_t k_chunkBytes = 256 * 1024;
            // sizeof(Value<t_field>) is the positive byte count of one field value.
            const std::size_t bufferRows = std::min(
                commonRows, std::max<std::size_t>(1, k_chunkBytes / sizeof(Value<t_field>)));
            std::unique_ptr<Value<t_field>[]> deviceValues(new Value<t_field>[bufferRows]);
            for (std::size_t firstRow = 0; firstRow < commonRows;)
            {
                const std::size_t chunkRows = std::min(bufferRows, commonRows - firstRow);
                completeOnStream([&]
                    {
                        readColumn<t_field>(deviceValues.get(), firstRow, chunkRows, stream);
                    }, stream);
                for (std::size_t chunkRowIndex = 0; chunkRowIndex < chunkRows; ++chunkRowIndex)
                {
                    if (!equalFieldValues(objects_[firstRow + chunkRowIndex].*t_field::k_member, deviceValues[chunkRowIndex]))
                    {
                        return false;
                    }
                }
                firstRow += chunkRows;
            }
            return true;
        }

        /// Returns the current device after checking that the supplied stream belongs to it.
        static int currentStreamDevice(cudaStream_t stream)
        {
            const int selectedDevice = currentDevice();
            int streamDevice = -1;
            throwOnCudaError(cudaStreamGetDevice(stream, &streamDevice));
            if (streamDevice != selectedDevice)
            {
                throw std::logic_error("The CUDA stream must belong to the current device.");
            }
            return selectedDevice;
        }

        // Queued copies must finish before host buffers can be returned to the caller or destroyed on error.
        /// Runs a CUDA operation and waits for the stream before returning or propagating an error.
        /// @tparam t_operation Callable that enqueues work on the supplied stream.
        /// @param stream Stream waited on before caller-owned buffers can be released.
        template <class t_operation>
        static void completeOnStream(const t_operation& operation, cudaStream_t stream)
        {
            try
            {
                operation();
            }
            catch (...)
            {
                cudaStreamSynchronize(stream);
                throw;
            }
            throwOnCudaError(cudaStreamSynchronize(stream));
        }

        /// Checks at compile time that the selection is nonempty, unique and registered.
        /// @tparam t_selectedFields Field tags requested by a transfer or view.
        template <class... t_selectedFields>
        static constexpr void validateSelection()
        {
            static_assert(sizeof...(t_selectedFields) > 0, "Specify at least one field tag.");
            static_assert(sizeof(DeviceLayout<t_selectedFields...>) > 0, "Field tags must form a valid layout.");
            static_assert((std::is_base_of_v<Column<t_selectedFields>, DeviceView> && ...),
                          "Every requested field must be registered in the device layout.");
        }

        /// Verifies that the requested columns are ready on the current GPU.
        /// @tparam t_selectedFields Field tags whose availability is required.
        template <class... t_selectedFields>
        void requireAvailableColumns() const
        {
            if (!(std::get<StoredColumn<t_selectedFields>>(columns_).ready && ...))
            {
                throw std::logic_error("Upload each requested field before accessing it on the GPU.");
            }
            if (deviceId_ >= 0 && currentDevice() != deviceId_)
            {
                throw std::logic_error("Select the GPU that owns this storage.");
            }
        }

        /// Requires a successful full upload after the device rows are invalidated.
        void requireAlignedLayout() const
        {
            if (requiresFullUpload_)
            {
                throw std::logic_error("Call upload(stream) to synchronize the full row layout before accessing device fields.");
            }
        }

        /// Allocates a host buffer for one packed device column.
        /// @tparam t_field Field tag that determines the element size.
        template <class t_field>
        std::unique_ptr<std::byte[]> allocateDownloadBuffer() const
        {
            return std::unique_ptr<std::byte[]>(new std::byte[deviceRowCount_ * sizeof(Value<t_field>)]);
        }

        /// Copies packed field values into the corresponding members of the host rows.
        /// @tparam t_field Field tag identifying the members to write.
        template <class t_field>
        void unpack(const std::byte* packedFieldBytes)
        {
            constexpr std::size_t k_fieldSizeBytes = sizeof(Value<t_field>);
            for (std::size_t objectIndex = 0; objectIndex < size(); ++objectIndex)
            {
                std::memcpy(std::addressof(objects_[objectIndex].*t_field::k_member),
                            packedFieldBytes + objectIndex * k_fieldSizeBytes, k_fieldSizeBytes);
            }
        }

        /// Returns the CUDA device selected by the calling thread.
        static int currentDevice()
        {
            int currentDeviceId = -1;
            throwOnCudaError(cudaGetDevice(&currentDeviceId));
            return currentDeviceId;
        }

        /// Builds a device view after validating the field selection and row layout.
        /// @tparam t_readOnly Whether the returned view exposes only read-only elements.
        /// @tparam t_selectedFields Unique registered field tags to borrow.
        template <bool t_readOnly, class... t_selectedFields>
        DeviceFieldView<t_readOnly, t_selectedFields...> deviceFieldView() const
        {
            validateSelection<t_selectedFields...>();
            requireAlignedLayout();
            requireAvailableColumns<t_selectedFields...>();
            return {Column<t_selectedFields, t_readOnly>{std::get<StoredColumn<t_selectedFields>>(columns_).data}...,
                    deviceRowCount_};
        }

#endif

        std::vector<t_hostRow> objects_{};  ///< Host objects in the same order as each device column.
#if FUNDEMGAMMA_HAS_CUDA
        std::tuple<StoredColumn<t_fields>...> columns_{};  ///< GPU allocation and upload state for each registered field.
        std::size_t deviceRowCount_{0};  ///< Logical GPU rows, including rows that have not been downloaded.
        bool requiresFullUpload_{true};  ///< True when device access requires another full upload.
        int deviceId_{-1};  ///< Owning GPU index, or -1 before binding to a GPU.
#endif
    };
} // namespace fundem
