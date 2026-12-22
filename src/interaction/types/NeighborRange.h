/// @file NeighborRange.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"

#if FUNDEMGAMMA_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <vector>

namespace fundem
{
    /// Declares the host-row and device-column storage used by the range table.
    /// @tparam t_hostRow Type of a host table row.
    /// @tparam t_layout Device layout that registers the column fields.
    template <class t_hostRow, class t_layout>
    class HostDeviceStorage;

    /// Locates one search owner's entries in the current neighbor or contact table.
    class NeighborRange
    {
    public:
        /// Returns the number of entries owned by this row.
        FUNDEM_MATH_HD constexpr int count() const noexcept
        {
            return count_;
        }
        /// Returns the inclusive sum of counts through this row.
        FUNDEM_MATH_HD constexpr int endOffset() const noexcept
        {
            return endOffset_;
        }

        /// Returns the first entry after the inclusive scan has set the end offset.
        FUNDEM_MATH_HD constexpr int beginOffset() const noexcept
        {
            return endOffset_ - count_;
        }

        /// Sets the number of entries found for this owner in the current search.
        void setCount(int count) noexcept;
        /// Sets the one-past-the-end offset in the current entry table.
        void setEndOffset(int endOffset) noexcept;

    private:
        int count_{0};     ///< Number of entries owned by this row.
        int endOffset_{0}; ///< Inclusive sum of counts through this row.

    public:
        inline static constexpr auto k_countMember = &NeighborRange::count_;
        using CountField = MemberField<&k_countMember>;
        inline static constexpr auto k_endOffsetMember = &NeighborRange::endOffset_;
        using EndOffsetField = MemberField<&k_endOffsetMember>;

        using Layout = DeviceLayout<CountField, EndOffsetField>;
        using Storage = HostDeviceStorage<NeighborRange, Layout>;

        /// Computes host end offsets from nonnegative owner counts and returns the total.
        /// Throws std::invalid_argument for a negative count or std::length_error for overflow before writing offsets.
        static int computeEndOffsets(std::vector<NeighborRange>& ranges);

#if FUNDEMGAMMA_HAS_CUDA
        /// Enqueues the inclusive scan for all rows on the supplied stream.
        /// A negative count or a sum above INT_MAX sets this and all later end offsets to -1.
        /// Check the final end offset before using the ranges to address device rows.
        /// @param[in,out] ranges Aligned device rows containing the current counts.
        static void launchComputePrefixSumOnDevice(Storage& ranges, cudaStream_t stream);
        /// Uses caller-owned scratch for graph replay. A null workspace queries the number of bytes.
        static void launchComputePrefixSumOnDevice(
            Storage& ranges, void* workspace, std::size_t& workspaceBytes, cudaStream_t stream);
        /// Downloads the final scanned offset and returns zero for an empty table.
        /// Throws std::range_error when the scan marked an invalid or overflowing count.
        static int downloadTotalCount(const Storage& ranges, cudaStream_t stream);
#endif
    };
} // namespace fundem
