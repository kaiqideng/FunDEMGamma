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
        spatialGridMappingWorkspace_.ensureRowsDevice(workspaceBytes, stream);
    }

    std::size_t SpatialGridStorage::launchSortAndSelectSpatialCells(
        int spatialGridLevelIndex,
        HostDeviceStorage<std::byte>::DeviceView workspace,
        cudaStream_t stream)
    {
        const auto& spatialGridLevel = gridLevels_[spatialGridLevelIndex];
        const int firstParticleRow = spatialGridLevel.sortedParticleRowBegin_;
        const int firstSpatialCellRow = spatialGridLevel.cellRowBegin_;
        const int levelParticleCount = spatialGridLevel.sortedParticleRowEnd_ - firstParticleRow;
        const auto sortedParticles = sortedParticles_.device();
        const auto spatialCells = cells_.device();
        auto* sortedHashes = sortedParticles.fieldData<SortedGridParticle::CellHashField>() + firstParticleRow;
        const int* particleIndices = particleIndicesInSpatialGridLevelOrder_.device().data_ + firstParticleRow;

        // Stable sorting retains the original particle index order for equal hashes.
        std::size_t sortBytes = workspace.size_;
        throwOnCudaError(cub::DeviceRadixSort::SortPairs(
            workspace.data_, sortBytes, unsortedSpatialCellHashes_.device().data_, sortedHashes, particleIndices,
            sortedParticles.fieldData<SortedGridParticle::ParticleIndexField>() + firstParticleRow,
            levelParticleCount, 0, spatialGridLevel.cellHashBitCount_, stream));

        // The first sorted row for each distinct hash is its global begin offset.
        std::size_t selectBytes = workspace.size_;
        throwOnCudaError(cub::DeviceSelect::UniqueByKey(
            workspace.data_, selectBytes, sortedHashes, thrust::make_counting_iterator(firstParticleRow),
            spatialCells.fieldData<GridCell::CellHashField>() + firstSpatialCellRow,
            spatialCells.fieldData<GridCell::SortedParticleRowBeginField>() + firstSpatialCellRow,
            occupiedSpatialCellCounts_.device().data_ + spatialGridLevelIndex, levelParticleCount, stream));
        return std::max(sortBytes, selectBytes);
    }
} // namespace fundem
