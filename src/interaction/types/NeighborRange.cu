/// @file NeighborRange.cu
#include "NeighborRange.h"

#include "data/CudaStatus.h"
#include "data/HostDeviceStorage.h"

#include <cub/device/device_scan.cuh>
#include <thrust/iterator/transform_iterator.h>

#include <climits>
#include <cstddef>
#include <stdexcept>

namespace fundem
{
    namespace
    {
        /// Combines GPU scan counts and marks all subsequent offsets after an invalid count or total.
        class AddRangeCounts
        {
        public:
            /// Adds two counts or partial offsets and propagates the invalid-range sentinel.
            FUNDEM_MATH_HD constexpr int operator()(int first, int second = 0) const noexcept
            {
                if (first < 0 || second < 0 || first > INT_MAX - second)
                {
                    return -1;
                }
                return first + second;
            }
        };
    } // namespace

    void NeighborRange::launchComputePrefixSumOnDevice(Storage& ranges, cudaStream_t stream)
    {
        std::size_t workspaceBytes{};
        launchComputePrefixSumOnDevice(ranges, nullptr, workspaceBytes, stream);
        if (workspaceBytes == 0)
        {
            return;
        }
        void* workspace = nullptr;
        throwOnCudaError(cudaMallocAsync(&workspace, workspaceBytes, stream));
        try
        {
            launchComputePrefixSumOnDevice(ranges, workspace, workspaceBytes, stream);
        }
        catch (...)
        {
            cudaFreeAsync(workspace, stream);
            throw;
        }
        throwOnCudaError(cudaFreeAsync(workspace, stream));
    }

    void NeighborRange::launchComputePrefixSumOnDevice(
        Storage& ranges, void* workspace, std::size_t& workspaceBytes, cudaStream_t stream)
    {
        const auto counts = ranges.device<CountField>();
        const auto endOffsets = ranges.device<EndOffsetField>();
        if (counts.size_ == 0)
        {
            return;
        }

        // The unary call adds zero to normalize even a negative first count to -1.
        const auto normalizedCounts = thrust::make_transform_iterator(counts.data_, AddRangeCounts{});
        throwOnCudaError(cub::DeviceScan::InclusiveScan(
            workspace, workspaceBytes, normalizedCounts, endOffsets.data_, AddRangeCounts{}, counts.size_, stream));
    }

    int NeighborRange::downloadTotalCount(const Storage& ranges, cudaStream_t stream)
    {
        const auto offsets = ranges.device<EndOffsetField>();
        if (offsets.size_ == 0)
        {
            return 0;
        }

        int totalCount = 0;
        throwOnCudaError(cudaMemcpyAsync(
            &totalCount, offsets.data_ + offsets.size_ - 1, sizeof(totalCount), cudaMemcpyDeviceToHost, stream));
        throwOnCudaError(cudaStreamSynchronize(stream));
        if (totalCount < 0)
        {
            throw std::range_error("The final device neighbor range end offset is negative.");
        }
        return totalCount;
    }
} // namespace fundem
