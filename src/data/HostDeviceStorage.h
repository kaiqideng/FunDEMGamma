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
    namespace detail
    {
        /// Selects the whole row for plain values. This trait has no runtime state.
        /// @tparam t_row Element type stored on the host.
        template <class t_row, class = void>
        class StorageLayout
        {
        public:
            using Type = DeviceLayout<t_row>;
        };

        /// Selects the registered columns of a multi-field record.
        /// @tparam t_row Record declaring its device layout.
        template <class t_row>
        class StorageLayout<t_row, std::void_t<typename t_row::Layout>>
        {
        public:
            using Type = typename t_row::Layout;
        };
    } // namespace detail

    /// Owns host rows and one GPU array per registered member or one array of plain values.
    /// The first nonempty upload or device allocation binds the storage to the caller's current GPU.
    /// Pass the owning device's stream to transfers.
    /// Order access from other streams explicitly. Finish all kernels using borrowed views before destruction.
    /// @tparam t_hostRow Record with a Layout or a transferable value such as int, Real or Vec3.
    /// @tparam t_layout DeviceLayout listing the members that have device columns.
    template <class t_hostRow, class t_layout = typename detail::StorageLayout<t_hostRow>::Type>
    class HostDeviceStorage;

    /// Implements host rows and device columns for an ordered list of registered fields.
    /// @tparam t_hostRow Plain value or record containing the device fields.
    /// @tparam t_fields Whole-row type for plain storage or unique field tags for a record.
    template <class t_hostRow, class... t_fields>
    class HostDeviceStorage<t_hostRow, DeviceLayout<t_fields...>>
    {
        static_assert(sizeof(DeviceLayout<t_fields...>) > 0, "The field layout must be valid.");
        static_assert(sizeof...(t_fields) > 0, "Register at least one device field.");
        static constexpr bool k_singleValue = (std::is_same_v<t_fields, t_hostRow> && ...);
        static_assert(!std::is_same_v<t_hostRow, bool>, "Use unsigned char for addressable flags.");

        /// Selects either the complete row or one registered member, preserving constness.
        /// @tparam t_field Row type for a single value, or the field tag for a record member.
        /// @tparam t_row Mutable or const host row.
        template <class t_field, class t_row>
        static decltype(auto) fieldValue(t_row& row) noexcept
        {
            if constexpr (k_singleValue)
            {
                static_assert(std::is_same_v<t_field, t_hostRow>);
                return (row);
            }
            else
            {
                static_assert(std::is_member_object_pointer_v<decltype(t_field::k_member)>);
                return (row.*t_field::k_member);
            }
        }

        /// Value type of a device column, including array-valued members.
        /// @tparam t_field Whole-row type or registered field tag.
        template <class t_field>
        using Value = std::remove_reference_t<decltype(fieldValue<t_field>(std::declval<t_hostRow&>()))>;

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

            Element* data_{};  ///< Null until device memory is allocated.
        };

        /// Tracks the device allocation and availability of one field.
        /// @tparam t_field Field tag identifying this storage-owned device column.
        template <class t_field>
        class StoredColumn : public Column<t_field>
        {
        public:
            std::size_t capacity_{};  ///< Number of allocated field elements on the device.
            bool ready_{};  ///< True after the corresponding upload completes.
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
        ConstHostView viewHost() const noexcept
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
            const t_fieldView& view_;  ///< Borrowed view supplying the device field pointers.
            std::size_t objectIndex_;  ///< Row shared by all selected fields.

            /// Accesses a selected field at the borrowed row index.
            /// @tparam t_field Field tag included in the borrowed view.
            template <class t_field>
            __device__ decltype(auto) get() const
            {
                return view_.template get<t_field>(objectIndex_);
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
            std::size_t size_{};  ///< Number of objects accessible through this view.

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
                return static_cast<const Column<t_field, t_readOnly>&>(*this).data_;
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
        class ConstRecordView : private DeviceView
        {
        public:
            using DeviceView::size_;

            /// Borrows the uploaded field pointers for read-only access.
            explicit ConstRecordView(const DeviceView& fields) noexcept : DeviceView(fields)
            {
            }

            /// Borrows this view at objectIndex. The view must outlive the row.
            __device__ FieldRow<ConstRecordView> row(std::size_t objectIndex) const &
            {
                return {*this, objectIndex};
            }
            /// Prevents a row from borrowing a temporary read-only view.
            __device__ FieldRow<ConstRecordView> row(std::size_t) const && = delete;

            /// Reads the field at objectIndex, which must be less than size.
            /// @tparam t_field Field tag registered in the complete device layout.
            template <class t_field>
            __device__ const Value<t_field>& get(std::size_t objectIndex) const
            {
                return DeviceView::template get<t_field>(objectIndex);
            }
        };

        /// Single-value views expose a const data pointer. Record views retain read-only field access.
        using ConstDeviceView = std::conditional_t<k_singleValue, ConstFieldView<t_fields...>, ConstRecordView>;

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
            const std::size_t commonRows = std::min(size(), rowCountDevice_);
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
            downloadFields<t_selectedFields...>(rowCountDevice_, stream);
        }

        /// Materializes only the active prefix, keeping every allocated device row available for reuse.
        /// @param rowCount Number of rows to copy. Throws std::out_of_range if it exceeds the device size.
        /// @param stream Stream ordering the reads. The host prefix is ready on return.
        void downloadPrefix(std::size_t rowCount, cudaStream_t stream)
        {
            downloadFields<t_fields...>(rowCount, stream);
        }

        /// Ensures at least minimumRows writable device rows, preserving previous device values.
        /// Uploads a pending host layout first. Newly exposed device rows use the host type's defaults.
        /// Growth can invalidate borrowed device views. Host rows are materialized on download.
        void ensureRowsDevice(std::size_t minimumRows, cudaStream_t stream)
        {
            if (requiresFullUpload_)
            {
                upload(stream);
            }
            if (device().size_ >= minimumRows)
            {
                return;
            }
            idDevice_ = currentStreamDevice(stream);
            const auto defaultRow = initialRow();
            completeOnStream([&]
            {
                (growColumnDevice<t_fields>(defaultRow, minimumRows, stream), ...);
            }, stream);
            rowCountDevice_ = minimumRows;
        }

        /// Sets the logical device row count, retaining capacity on shrink. Host rows change on download.
        /// Rows exposed by a later growth start with the host type's defaults.
        void resizeRowsDevice(std::size_t rowCount, cudaStream_t stream)
        {
            ensureRowsDevice(rowCount, stream);
            rowCountDevice_ = rowCount;
        }

        /// Resizes both tables, retaining each side's prefix and defaulting its new rows.
        /// A pending host layout supplies the contents of all columns on the device.
        void resizeRows(std::size_t rowCount, cudaStream_t stream)
        {
            const std::size_t previousHostRowCount = size();
            if (rowCount > previousHostRowCount)
            {
                resizeHostBuffer(rowCount);
            }
            try
            {
                if (requiresFullUpload_)
                {
                    uploadAllRows(rowCount, stream);
                }
                else
                {
                    resizeRowsDevice(rowCount, stream);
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
            const std::size_t commonRows = std::min(size(), rowCountDevice_);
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

        /// Uses the same initial value for creation and subsequent host or device growth.
        /// @param objectCount Number of initial host rows.
        /// @param initialValue Default for a single-value array, e.g. -1 for unassigned indices.
        HostDeviceStorage(std::size_t objectCount, const t_hostRow& initialValue)
            : initialValue_(initialValue), objects_(objectCount, initialValue)
        {
            static_assert(k_singleValue, "Only single-value storage accepts an explicit initial value.");
        }

        /// Disallows copying an owner of device allocations.
        HostDeviceStorage(const HostDeviceStorage&) = delete;
        /// Disallows replacing owned allocations by copy assignment.
        HostDeviceStorage& operator=(const HostDeviceStorage&) = delete;

#if FUNDEMGAMMA_HAS_CUDA
        /// Releases allocated field arrays on their owning GPU and restores the caller's device.
        ~HostDeviceStorage()
        {
            if (idDevice_ < 0)
            {
                return;
            }
            int previousDeviceId = -1;
            if (cudaGetDevice(&previousDeviceId) != cudaSuccess)
            {
                return;
            }
            if (previousDeviceId != idDevice_ && cudaSetDevice(idDevice_) != cudaSuccess)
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
            (releaseColumn(std::get<StoredColumn<t_fields>>(columns_).data_), ...);
            cudaStreamSynchronize(cudaStreamPerThread);
            if (previousDeviceId != idDevice_)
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
            return fieldValue<t_field>(host(objectIndex));
        }

        /// Accesses a read-only host member directly by its field tag.
        /// @tparam t_field Field tag identifying the accessed member.
        template <class t_field>
        const Value<t_field>& host(std::size_t objectIndex) const
        {
            return fieldValue<t_field>(host(objectIndex));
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
                resizeHostBuffer(objectCount);
#if FUNDEMGAMMA_HAS_CUDA
                requiresFullUpload_ = true;
#endif
            }
        }

        /// Exchanges the host rows and their capacity with a caller-owned buffer. Requires a full upload.
        /// @param[in,out] rows New host layout on entry, previous layout on return.
        void swapRowsHost(std::vector<t_hostRow>& rows) noexcept
        {
            objects_.swap(rows);
#if FUNDEMGAMMA_HAS_CUDA
            requiresFullUpload_ = true;
#endif
        }

        /// Replaces the host layout in one commit. Old device allocations may be reused by the next full upload.
        void replaceRowsHost(std::vector<t_hostRow>&& rows) noexcept
        {
            swapRowsHost(rows);
        }

#if FUNDEMGAMMA_HAS_CUDA
        /// Requires a full upload after an in-place replacement of the host rows.
        void invalidateRowsDevice() noexcept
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
        std::size_t capacityHost() const noexcept
        {
            return objects_.capacity();
        }

        /// Reports whether resizing to rowCount can retain every current row.
        bool canGrowTo(std::size_t rowCount) const noexcept
        {
#if FUNDEMGAMMA_HAS_CUDA
            return objects_.size() <= rowCount && rowCountDevice_ <= rowCount;
#else
            return objects_.size() <= rowCount;
#endif
        }

#if FUNDEMGAMMA_HAS_CUDA
        /// Returns the available device rows, including inactive capacity reserved by a search.
        /// An empty or pending layout has no accessible device rows until the next full upload.
        std::size_t deviceRowCount() const noexcept
        {
            return requiresFullUpload_ ? 0 : rowCountDevice_;
        }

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
            return fieldViewDevice<false, t_selectedFields...>();
        }

        /// Returns read-only pointers to the requested, uploaded columns.
        /// @tparam t_selectedFields Unique registered field tags included in the read-only view.
        template <class... t_selectedFields>
        ConstFieldView<t_selectedFields...> device() const
        {
            return fieldViewDevice<true, t_selectedFields...>();
        }

        /// Returns a read-only view after the current row layout has been uploaded.
        ConstDeviceView readOnlyDevice() const
        {
            if constexpr (k_singleValue)
            {
                return fieldViewDevice<true, t_fields...>();
            }
            else
            {
                return ConstDeviceView(fieldViewDevice<false, t_fields...>());
            }
        }
#endif

    private:
        /// Grows plain arrays with their configured value and constructs new records in place.
        void resizeHostBuffer(std::size_t rowCount)
        {
            if constexpr (k_singleValue)
            {
                objects_.resize(rowCount, initialValue_);
            }
            else
            {
                objects_.resize(rowCount);
            }
        }

        /// Returns the source row for initializing newly exposed device values.
        t_hostRow initialRow() const
        {
            if constexpr (k_singleValue)
            {
                return initialValue_;
            }
            else
            {
                return t_hostRow{};
            }
        }

#if FUNDEMGAMMA_HAS_CUDA
        /// Replaces the full device layout and publishes the new device size only after the upload succeeds.
        /// @param stream Stream that orders the copies and completes them before return.
        void uploadAllRows(std::size_t rowCount, cudaStream_t stream)
        {
            bindUploadDevice(rowCount, stream);
            requiresFullUpload_ = true;
            uploadFields<t_fields...>(rowCount, stream);
            rowCountDevice_ = rowCount;
            requiresFullUpload_ = false;
        }

        /// Validates the stream and owning GPU before invalidating any current device rows.
        void bindUploadDevice(std::size_t rowCount, cudaStream_t stream)
        {
            if (idDevice_ >= 0 || rowCount > 0)
            {
                const int currentDeviceId = currentStreamDevice(stream);
                if (idDevice_ >= 0 && currentDeviceId != idDevice_)
                {
                    throw std::logic_error("Select the GPU that owns this storage before uploading.");
                }
                idDevice_ = currentDeviceId;
            }
        }

        /// Uploads the requested columns and marks them ready once all copies finish.
        /// @tparam t_selectedFields Registered field tags to upload.
        template <class... t_selectedFields>
        void uploadFields(std::size_t rowCount, cudaStream_t stream)
        {
            if (rowCount > 0)
            {
                ((std::get<StoredColumn<t_selectedFields>>(columns_).ready_ = false), ...);
                completeOnStream([&]
                    {
                        (uploadColumn<t_selectedFields>(rowCount, stream), ...);
                    }, stream);
            }
            ((std::get<StoredColumn<t_selectedFields>>(columns_).ready_ = true), ...);
        }

        /// Copies contiguous values directly or gathers one strided field from the host records.
        /// @tparam t_field Field tag for the member to copy.
        /// @param stream Stream that orders allocation and copy work. The caller waits before changing host rows.
        template <class t_field>
        void uploadColumn(std::size_t rowCount, cudaStream_t stream)
        {
            constexpr std::size_t k_fieldSizeBytes = sizeof(Value<t_field>);
            writeColumnDevice<t_field>(rowCount, [&](Value<t_field>* destination)
            {
                if constexpr (k_singleValue)
                {
                    throwOnCudaError(cudaMemcpyAsync(destination, objects_.data(), rowCount * k_fieldSizeBytes,
                                                     cudaMemcpyHostToDevice, stream));
                }
                else
                {
                    const auto* firstHostField = std::addressof(objects_.front().*t_field::k_member);
                    throwOnCudaError(cudaMemcpy2DAsync(
                        destination, k_fieldSizeBytes, firstHostField, sizeof(t_hostRow),
                        k_fieldSizeBytes, rowCount, cudaMemcpyHostToDevice, stream));
                }
            }, stream);
        }

        /// Replaces the host rows once all selected columns of the requested prefix have arrived.
        /// @tparam t_selectedFields Registered field tags to restore.
        /// @param rowCount Number of leading device rows to materialize.
        /// @param stream Stream on the owning GPU, synchronized before unpacking the columns.
        template <class... t_selectedFields>
        void downloadFields(std::size_t rowCount, cudaStream_t stream)
        {
            device<t_selectedFields...>();
            if (rowCount > rowCountDevice_)
            {
                throw std::out_of_range("The active prefix exceeds the available device rows.");
            }
            if (rowCount == 0)
            {
                objects_.clear();
                return;
            }
            currentStreamDevice(stream);
            auto hostColumnBuffers = std::make_tuple(allocateDownloadBuffer<t_selectedFields>(rowCount)...);
            completeOnStream([&]
            {
                std::apply([&](const auto&... buffers)
                {
                    (readColumn<t_selectedFields>(buffers.get(), 0, rowCount, stream), ...);
                }, hostColumnBuffers);
            }, stream);
            objects_.resize(rowCount);
            std::apply([&](const auto&... fieldBuffers)
                {
                    (unpack<t_selectedFields>(fieldBuffers.get(), rowCount), ...);
                },
                       hostColumnBuffers);
        }

        /// Copies a contiguous device column range into caller-owned host memory.
        /// @tparam t_field Field tag of the requested column.
        /// @param stream Stream that orders the copy. The host buffer is ready after the stream completes it.
        template <class t_field>
        void readColumn(void* hostColumnBuffer, std::size_t firstRow, std::size_t rowCount, cudaStream_t stream) const
        {
            const auto* deviceFieldValues = std::get<StoredColumn<t_field>>(columns_).data_ + firstRow;
            throwOnCudaError(cudaMemcpyAsync(
                hostColumnBuffer, deviceFieldValues, rowCount * sizeof(Value<t_field>),
                cudaMemcpyDeviceToHost, stream));
        }

        /// Preserves existing device elements and initializes newly exposed column rows.
        /// @tparam t_field Field tag identifying the column to grow.
        /// @param stream Stream that orders column growth and initialization. The caller waits before releasing the default row.
        template <class t_field>
        void growColumnDevice(const t_hostRow& defaultRow, std::size_t minimumRows, cudaStream_t stream)
        {
            const auto* previousData = std::get<StoredColumn<t_field>>(columns_).data_;
            writeColumnDevice<t_field>(minimumRows, [&](Value<t_field>* destination)
            {
                if (destination != previousData && rowCountDevice_ > 0)
                {
                    throwOnCudaError(cudaMemcpyAsync(
                        destination, previousData, rowCountDevice_ * sizeof(Value<t_field>),
                        cudaMemcpyDeviceToDevice, stream));
                }
                fillRowsDevice(fieldValue<t_field>(defaultRow), destination + rowCountDevice_,
                               minimumRows - rowCountDevice_, stream);
            }, stream);
        }

        /// Fills new device elements by repeating one host value.
        /// @tparam t_fieldValue Type stored in each destination element.
        /// @param stream Stream for queued writes. The caller keeps the initial value alive until the writes finish.
        template <class t_fieldValue>
        static void fillRowsDevice(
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
        void writeColumnDevice(std::size_t minimumRows, t_columnWriter writeColumn, cudaStream_t stream)
        {
            auto& column = std::get<StoredColumn<t_field>>(columns_);
            if (minimumRows <= column.capacity_)
            {
                writeColumn(column.data_);
                return;
            }

            constexpr std::size_t k_fieldSizeBytes = sizeof(Value<t_field>);
            // Every field occupies at least one byte.
            constexpr std::size_t k_maxCapacity = std::numeric_limits<std::size_t>::max() / k_fieldSizeBytes;
            if (minimumRows > k_maxCapacity)
            {
                throw std::length_error("Device field allocation exceeds the representable byte count.");
            }
            const std::size_t newCapacity = column.capacity_ <= k_maxCapacity / 2
                ? std::max(minimumRows, 2 * column.capacity_) : minimumRows;
            Value<t_field>* newDeviceData = nullptr;
            throwOnCudaError(cudaMallocAsync(&newDeviceData, newCapacity * k_fieldSizeBytes, stream));
            const auto freeOnStream = [stream](Value<t_field>* data)
            {
                cudaFreeAsync(data, stream);
            };
            std::unique_ptr<Value<t_field>, decltype(freeOnStream)> replacement(newDeviceData, freeOnStream);
            writeColumn(replacement.get());
            if (column.data_ != nullptr)
            {
                throwOnCudaError(cudaFreeAsync(column.data_, stream));
            }
            column.data_ = replacement.release();
            column.capacity_ = newCapacity;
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
                    const auto& hostValue = fieldValue<t_field>(objects_[firstRow + chunkRowIndex]);
                    if (!equalFieldValues(hostValue, deviceValues[chunkRowIndex]))
                    {
                        return false;
                    }
                }
                firstRow += chunkRows;
            }
            return true;
        }

        /// Returns the selected device after verifying ownership of an explicit CUDA stream.
        static int currentStreamDevice(cudaStream_t stream)
        {
            const int selectedDevice = currentDevice();
            // Default stream handles always resolve in the calling thread's current context.
            if (stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread)
            {
                return selectedDevice;
            }
            // An event cannot be recorded on a foreign device. Destroying it does not wait for the stream.
            cudaEvent_t deviceEvent{};
            throwOnCudaError(cudaEventCreateWithFlags(&deviceEvent, cudaEventDisableTiming));
            const auto recordStatus = cudaEventRecord(deviceEvent, stream);
            const auto destroyStatus = cudaEventDestroy(deviceEvent);
            if (recordStatus == cudaErrorInvalidResourceHandle)
            {
                throw std::logic_error("The CUDA stream must belong to the current device.");
            }
            throwOnCudaError(recordStatus);
            throwOnCudaError(destroyStatus);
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
            if (!(std::get<StoredColumn<t_selectedFields>>(columns_).ready_ && ...))
            {
                throw std::logic_error("Upload each requested field before accessing it on the GPU.");
            }
            if (idDevice_ >= 0 && currentDevice() != idDevice_)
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
        static std::unique_ptr<std::byte[]> allocateDownloadBuffer(std::size_t rowCount)
        {
            return std::unique_ptr<std::byte[]>(new std::byte[rowCount * sizeof(Value<t_field>)]);
        }

        /// Copies packed field values into the corresponding members of the host rows.
        /// @tparam t_field Field tag identifying the members to write.
        template <class t_field>
        void unpack(const std::byte* packedFieldBytes, std::size_t rowCount)
        {
            constexpr std::size_t k_fieldSizeBytes = sizeof(Value<t_field>);
            if constexpr (k_singleValue)
            {
                std::memcpy(objects_.data(), packedFieldBytes, rowCount * k_fieldSizeBytes);
            }
            else
            {
                for (std::size_t objectIndex = 0; objectIndex < rowCount; ++objectIndex)
                {
                    std::memcpy(std::addressof(objects_[objectIndex].*t_field::k_member),
                                packedFieldBytes + objectIndex * k_fieldSizeBytes, k_fieldSizeBytes);
                }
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
        DeviceFieldView<t_readOnly, t_selectedFields...> fieldViewDevice() const
        {
            validateSelection<t_selectedFields...>();
            requireAlignedLayout();
            requireAvailableColumns<t_selectedFields...>();
            return {Column<t_selectedFields, t_readOnly>{std::get<StoredColumn<t_selectedFields>>(columns_).data_}...,
                    rowCountDevice_};
        }

#endif

        // A multi-field record can be large. Its defaults are constructed only when needed.
        std::conditional_t<k_singleValue, t_hostRow, std::tuple<>> initialValue_{};
        std::vector<t_hostRow> objects_{};  ///< Host objects in the same order as each device column.
#if FUNDEMGAMMA_HAS_CUDA
        std::tuple<StoredColumn<t_fields>...> columns_{};  ///< GPU allocation and upload state for each registered field.
        std::size_t rowCountDevice_{0};  ///< Logical GPU rows, including rows that have not been downloaded.
        bool requiresFullUpload_{true};  ///< True when device access requires another full upload.
        int idDevice_{-1};  ///< Owning GPU index, or -1 before binding to a GPU.
#endif
    };
} // namespace fundem
