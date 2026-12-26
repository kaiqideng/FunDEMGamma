/// @file SpatialGridStorage.cu
#include "SpatialGridStorage.h"

#include "data/CudaStatus.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>

namespace fundem
{
    void SpatialGridStorage::upload(cudaStream_t stream)
    {
        cells_.upload(stream);
        sortedParticles_.upload(stream);
        particleIndicesInSpatialGridLevelOrder_.upload(stream);

        occupiedSpatialCellCounts_.resizeHost(gridLevelCount_);
        int largestLevelParticleCount = 0;
        for (int spatialGridLevelIndex = 0; spatialGridLevelIndex < gridLevelCount_; ++spatialGridLevelIndex)
        {
            occupiedSpatialCellCounts_.host(spatialGridLevelIndex) = cellCount(spatialGridLevelIndex);
            largestLevelParticleCount = std::max(largestLevelParticleCount, particleCount(spatialGridLevelIndex));
        }
        occupiedSpatialCellCounts_.upload(stream);
        unsortedSpatialCellHashes_.ensureRowsDevice(largestLevelParticleCount, stream);

        // Levels run sequentially. Query both CUB operations before any graph capture and reuse the largest request.
        std::size_t workspaceBytes = 0;
        for (int spatialGridLevelIndex = 0; spatialGridLevelIndex < gridLevelCount_; ++spatialGridLevelIndex)
        {
            if (particleCount(spatialGridLevelIndex) != 0)
            {
                const auto levelBytes = launchSortAndSelectSpatialCells(spatialGridLevelIndex, {}, stream);
                workspaceBytes = std::max(workspaceBytes, levelBytes);
            }
        }
        spatialGridCellMappingWorkspace_.ensureRowsDevice(workspaceBytes, stream);
    }

    std::size_t SpatialGridStorage::launchSortAndSelectSpatialCells(
        int spatialGridLevelIndex,
        HostDeviceStorage<std::byte>::DeviceView spatialGridCellMappingWorkspace,
        cudaStream_t stream)
    {
        const auto& spatialGridLevel = gridLevels_[spatialGridLevelIndex];
        const int sortedParticleRowBegin = spatialGridLevel.sortedParticleRowBegin_;
        const int firstSpatialCellRow = spatialGridLevel.cellRowBegin_;
        const int particleCountInSpatialGridLevel = spatialGridLevel.sortedParticleRowEnd_ - sortedParticleRowBegin;
        const auto sortedParticles = sortedParticles_.device();
        const auto spatialCells = cells_.device();
        auto* sortedSpatialCellHashes =
            sortedParticles.fieldData<SortedGridParticle::CellHashField>() + sortedParticleRowBegin;
        const auto* particleIndicesInSpatialGridLevel =
            particleIndicesInSpatialGridLevelOrder_.device().data_ + sortedParticleRowBegin;

        // Stable sorting retains the original particle index order for equal hashes.
        std::size_t sortBytes = spatialGridCellMappingWorkspace.size_;
        throwOnCudaError(cub::DeviceRadixSort::SortPairs(
            spatialGridCellMappingWorkspace.data_, sortBytes,
            unsortedSpatialCellHashes_.device().data_, sortedSpatialCellHashes, particleIndicesInSpatialGridLevel,
            sortedParticles.fieldData<SortedGridParticle::ParticleIndexField>() + sortedParticleRowBegin,
            particleCountInSpatialGridLevel, 0, spatialGridLevel.cellHashBitCount_, stream));

        // The first sorted row for each distinct hash is its global begin offset.
        std::size_t selectBytes = spatialGridCellMappingWorkspace.size_;
        throwOnCudaError(cub::DeviceSelect::UniqueByKey(
            spatialGridCellMappingWorkspace.data_, selectBytes,
            sortedSpatialCellHashes, thrust::make_counting_iterator(sortedParticleRowBegin),
            spatialCells.fieldData<GridCell::CellHashField>() + firstSpatialCellRow,
            spatialCells.fieldData<GridCell::SortedParticleRowBeginField>() + firstSpatialCellRow,
            occupiedSpatialCellCounts_.device().data_ + spatialGridLevelIndex, particleCountInSpatialGridLevel, stream));
        return std::max(sortBytes, selectBytes);
    }
} // namespace fundem
