/// @file neighborRangeGpu.cu
#include "../CudaTestStream.h"
#include "interaction/storage/ContactHistoryRangeStorage.h"
#include "interaction/storage/LevelSetParticleNeighborStorage.h"
#include "interaction/storage/NeighborRangeStorage.h"
#include "math/Constants.h"

#include <cuda_runtime.h>

#include <array>
#include <climits>
#include <cstddef>
#include <cstdio>

namespace
{
    using namespace fundem;

    __global__ void captureHistoryEndsKernel(
        NeighborRangeStorage::ConstDeviceView ranges,
        ContactHistoryRangeStorage::DeviceView histories)
    {
        const std::size_t ownerIndex = threadIdx.x;
        histories.get<ContactHistoryRange::EndOffsetField>(ownerIndex) =
            ranges.get<NeighborRange::EndOffsetField>(ownerIndex);
    }

    __global__ void assignCountsKernelDevice(NeighborRangeStorage::DeviceView ranges)
    {
        const std::size_t ownerIndex = blockIdx.x * blockDim.x + threadIdx.x;
        if (ownerIndex < ranges.size)
        {
            ranges.get<NeighborRange::CountField>(ownerIndex) = static_cast<int>(ownerIndex % 5);
        }
    }

    bool launchCheckPrefixSumDevice(cudaStream_t stream)
    {
        NeighborRangeStorage empty;
        empty.upload(stream);
        NeighborRange::launchComputePrefixSumOnDevice(empty, stream);
        if (empty.device<NeighborRange::EndOffsetField>().size != 0)
        {
            return false;
        }

        constexpr int k_ownerCount = 16387;
        constexpr int k_threadsPerBlock = 128;
        constexpr int k_blockCount = (k_ownerCount + k_threadsPerBlock - 1) / k_threadsPerBlock;
        NeighborRangeStorage ranges(k_ownerCount);
        ranges.upload(stream);
        assignCountsKernelDevice<<<k_blockCount, k_threadsPerBlock, 0, stream>>>(ranges.device());
        if (cudaGetLastError() != cudaSuccess)
        {
            return false;
        }
        NeighborRange::launchComputePrefixSumOnDevice(ranges, stream);
        if (ranges.host(k_ownerCount - 1).endOffset() != 0 || ranges.host(1).count() != 0)
        {
            return false;
        }
        ranges.download(stream);
        int expectedEndOffset = 0;
        for (int ownerIndex = 0; ownerIndex < k_ownerCount; ++ownerIndex)
        {
            const int expectedCount = ownerIndex % 5;
            expectedEndOffset += expectedCount;
            if (ranges.host(ownerIndex).count() != expectedCount ||
                ranges.host(ownerIndex).endOffset() != expectedEndOffset)
            {
                return false;
            }
        }
        return true;
    }

    bool checkRangeEndOffsets(
        const std::array<int, 5>& counts,
        const std::array<int, 5>& expectedOffsets,
        cudaStream_t stream)
    {
        NeighborRangeStorage ranges(counts.size());
        for (std::size_t ownerIndex = 0; ownerIndex < counts.size(); ++ownerIndex)
        {
            ranges.host(ownerIndex).setCount(counts[ownerIndex]);
        }
        ranges.upload(stream);
        NeighborRange::launchComputePrefixSumOnDevice(ranges, stream);
        ranges.download<NeighborRange::EndOffsetField>(stream);
        for (std::size_t ownerIndex = 0; ownerIndex < counts.size(); ++ownerIndex)
        {
            if (ranges.host(ownerIndex).endOffset() != expectedOffsets[ownerIndex])
            {
                std::fprintf(stderr, "Expected offset %d for owner %zu, got %d\n", expectedOffsets[ownerIndex],
                             ownerIndex, ranges.host(ownerIndex).endOffset());
                return false;
            }
        }
        return true;
    }

    __global__ void accumulateNodeAreasKernel(LevelSetParticleNeighborStorage::DeviceView neighbors)
    {
        if (neighbors.get<LevelSetParticleNeighbor::NeighborParticleIndexField>(0) == 7)
        {
            const Real nodeArea = threadIdx.x == 0 ? 0.25 : 0.5;
            atomicAdd(&neighbors.get<LevelSetParticleNeighbor::TotalContactAreaField>(0), nodeArea);
        }
    }
}

int main()
{
    const fundem::test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    if (!launchCheckPrefixSumDevice(stream))
    {
        std::fprintf(stderr, "Device prefix sum failed for an empty or multi-block range table\n");
        return 1;
    }

    if (!checkRangeEndOffsets({INT_MAX, 1, INT_MAX, 1, 2}, {INT_MAX, -1, -1, -1, -1}, stream) ||
        !checkRangeEndOffsets({0, 1, INT_MAX - 1, 0, 0}, {0, 1, INT_MAX, INT_MAX, INT_MAX}, stream) ||
        !checkRangeEndOffsets({INT_MIN, 1, 2, 3, 4}, {-1, -1, -1, -1, -1}, stream) ||
        !checkRangeEndOffsets({2, 0, -7, 3, 4}, {2, 2, -1, -1, -1}, stream))
    {
        return 1;
    }

    const std::array<int, 3> currentCounts{2, 0, 3};
    const std::array<int, 3> previousEnds{0, 3, 4};
    const std::array<int, 3> expectedEnds{2, 2, 5};
    NeighborRangeStorage ranges(currentCounts.size());
    ContactHistoryRangeStorage histories(currentCounts.size());
    for (std::size_t ownerIndex = 0; ownerIndex < ranges.size(); ++ownerIndex)
    {
        ranges.host(ownerIndex).setEndOffset(previousEnds[ownerIndex]);
    }
    ranges.upload(stream);
    histories.upload(stream);
    for (std::size_t ownerIndex = 0; ownerIndex < ranges.size(); ++ownerIndex)
    {
        ranges.host(ownerIndex).setCount(currentCounts[ownerIndex]);
        ranges.host(ownerIndex).setEndOffset(0);
    }
    ranges.upload<NeighborRange::CountField>(stream);
    captureHistoryEndsKernel<<<1, 3, 0, stream>>>(ranges.readOnlyDevice(), histories.device());
    if (cudaGetLastError() != cudaSuccess)
    {
        return 1;
    }
    NeighborRange::launchComputePrefixSumOnDevice(ranges, stream);
    ranges.download<NeighborRange::EndOffsetField>(stream);
    histories.download(stream);
    for (std::size_t ownerIndex = 0; ownerIndex < ranges.size(); ++ownerIndex)
    {
        if (ranges.host(ownerIndex).endOffset() != expectedEnds[ownerIndex] ||
            histories.host(ownerIndex).endOffset() != previousEnds[ownerIndex])
        {
            std::fprintf(stderr, "Current or previous end offset failed for owner %zu\n", ownerIndex);
            return 1;
        }
    }

    LevelSetParticleNeighborStorage neighbors(2);
    neighbors.host(0).setNeighborParticleIndex(7);
    neighbors.host(1).setNeighborParticleIndex(11);
    neighbors.upload(stream);
    neighbors.host(0).setNeighborParticleIndex(9);
    accumulateNodeAreasKernel<<<1, 2, 0, stream>>>(neighbors.device());
    if (cudaGetLastError() != cudaSuccess)
    {
        return 1;
    }
    neighbors.download<LevelSetParticleNeighbor::TotalContactAreaField>(stream);
    if (neighbors.host(0).neighborParticleIndex() != 9 || neighbors.host(0).totalContactArea() != 0.75 ||
        neighbors.host(1).totalContactArea() != 0)
    {
        std::fprintf(stderr, "Per-pair area accumulation or field download failed\n");
        return 1;
    }
}
