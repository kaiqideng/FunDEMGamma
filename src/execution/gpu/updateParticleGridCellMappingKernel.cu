/// @file updateParticleGridCellMappingKernel.cu
#include "updateParticleGridCellMappingKernel.h"

#include "data/CudaStatus.h"
#include "execution/sharedCore/periodicBoundary.h"
#include "math/Indexing.h"
#include "particle/types/PointMass.h"
#include "spatialGrid/types/GridCell.h"
#include "spatialGrid/types/SortedGridParticle.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda_runtime.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace fundem
{
    namespace
    {
        constexpr int k_threadsPerBlock = 256;

        /// Allocates device scratch space and returns an owner that enqueues release on the same stream.
        /// @param stream Stream ordering buffer allocation, use and release.
        auto allocateDeviceBufferOnStream(std::size_t bufferBytes, cudaStream_t stream)
        {
            void* deviceBuffer{};
            throwOnCudaError(cudaMallocAsync(&deviceBuffer, bufferBytes, stream));
            const auto freeDeviceBuffer = [stream](void* devicePointer)
            {
                cudaFreeAsync(devicePointer, stream);
            };
            return std::unique_ptr<void, decltype(freeDeviceBuffer)>(deviceBuffer, freeDeviceBuffer);
        }

        /// Returns the number of CUDA blocks required for a nonempty row count.
        int computeBlockCount(int rowCount)
        {
            return 1 + (rowCount - 1) / k_threadsPerBlock;
        }

        /// Computes one cell hash per particle in the original index order saved for this level.
        /// @tparam t_periodic Wrap enabled axes before computing each particle cell hash.
        template <bool t_periodic>
        __global__ void computeParticleCellHashesKernel(
            std::int64_t* unsortedCellHashes,
            const int* gridLevelParticleIndices,
            const Vec3* particlePositions,
            Vec3 minimumBoundary,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            SpatialGridStorage::GridLevel gridLevel)
        {
            const int gridLevelParticleRow = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (gridLevelParticleRow >= gridLevel.sortedParticleRowEnd - gridLevel.sortedParticleRowBegin)
            {
                return;
            }
            const int particleIndex = gridLevelParticleIndices[gridLevelParticleRow];
            Vec3 position = particlePositions[particleIndex];
            if constexpr (t_periodic)
            {
                position = wrapPeriodicPosition(position, minimumBoundary, domainLength, periodicAxes);
            }
            unsortedCellHashes[gridLevelParticleRow] = computeParticleCellHash(
                position, minimumBoundary, gridLevel.inverseCellSize, gridLevel.cellCountsPerAxis);
        }

        /// Completes occupied sparse cell ranges and clears the unused rows within the grid level.
        __global__ void finishSparseCellRangesKernel(
            GridCellStorage::DeviceView cells,
            SpatialGridStorage::GridLevel gridLevel,
            const int* gridLevelOccupiedCellCount)
        {
            const int gridLevelCellRow = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (gridLevelCellRow >= gridLevel.sortedParticleRowEnd - gridLevel.sortedParticleRowBegin)
            {
                return;
            }
            const int cellRow = gridLevel.cellRowBegin + gridLevelCellRow;
            if (gridLevelCellRow < *gridLevelOccupiedCellCount)
            {
                cells.get<GridCell::SortedParticleRowEndField>(cellRow) =
                    gridLevelCellRow + 1 == *gridLevelOccupiedCellCount
                        ? gridLevel.sortedParticleRowEnd
                        : cells.get<GridCell::SortedParticleRowBeginField>(cellRow + 1);
            }
            else
            {
                cells.get<GridCell::CellHashField>(cellRow) = -1;
                cells.get<GridCell::SortedParticleRowBeginField>(cellRow) = -1;
                cells.get<GridCell::SortedParticleRowEndField>(cellRow) = -1;
            }
        }

        /// Stably sorts particles within each level and rebuilds the device mapping for current positions.
        /// @param[in,out] cells Cell hashes and sorted particle ranges.
        /// @param[in,out] sortedParticles Particle-index and hash tables updated on stream.
        /// @param[in,out] gridLevels Grid-level ranges and occupied cell ends.
        /// @param stream Stream ordering GPU work and the readback of occupied cell counts.
        void launchUpdateParticleGridCellMapping(
            GridCellStorage& cells,
            SortedGridParticleStorage& sortedParticles,
            SpatialGridStorage::GridLevel (&gridLevels)[SpatialGridStorage::k_maximumGridLevelCount],
            const SpatialGridStorage& grid,
            const int* particleIndicesByGridLevel,
            const Vec3* particlePositions,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            cudaStream_t stream)
        {
            const Vec3& minimumBoundary = grid.minimumBoundary();
            const auto hashKernel = hasPeriodicAxes(periodicAxes)
                ? computeParticleCellHashesKernel<true> : computeParticleCellHashesKernel<false>;
            const int gridLevelCount = grid.gridLevelCount();
            const auto deviceCells = cells.device();
            const auto deviceSortedParticles = sortedParticles.device();
            if (deviceSortedParticles.size == 0)
            {
                return;
            }

            int maxParticlesPerGridLevel = 0;
            for (int gridLevelIndex = 0; gridLevelIndex < gridLevelCount; ++gridLevelIndex)
            {
                const auto& gridLevel = gridLevels[gridLevelIndex];
                const int gridLevelParticleCount = gridLevel.sortedParticleRowEnd - gridLevel.sortedParticleRowBegin;
                maxParticlesPerGridLevel = std::max(maxParticlesPerGridLevel, gridLevelParticleCount);
            }
            // Each level reuses the unsorted hash buffer. Its occupied-cell count stays in the buffer until download.
            const std::size_t mappingBufferBytes =
                static_cast<std::size_t>(maxParticlesPerGridLevel) * sizeof(std::int64_t) +
                gridLevelCount * sizeof(int);
            const auto mappingBuffer = allocateDeviceBufferOnStream(mappingBufferBytes, stream);
            auto* unsortedCellHashes = static_cast<std::int64_t*>(mappingBuffer.get());
            auto* deviceOccupiedCellCounts = reinterpret_cast<int*>(unsortedCellHashes + maxParticlesPerGridLevel);
            throwOnCudaError(cudaMemsetAsync(deviceOccupiedCellCounts, 0, gridLevelCount * sizeof(int), stream));

            std::int64_t* sortedCellHashes = deviceSortedParticles.fieldData<SortedGridParticle::CellHashField>();
            int* sortedParticleIndices = deviceSortedParticles.fieldData<SortedGridParticle::ParticleIndexField>();
            std::int64_t* cellHashes = deviceCells.fieldData<GridCell::CellHashField>();
            int* cellBeginSortedParticleRows = deviceCells.fieldData<GridCell::SortedParticleRowBeginField>();
            for (int gridLevelIndex = 0; gridLevelIndex < gridLevelCount; ++gridLevelIndex)
            {
                const auto& gridLevel = gridLevels[gridLevelIndex];
                const int gridLevelParticleCount = gridLevel.sortedParticleRowEnd - gridLevel.sortedParticleRowBegin;
                if (gridLevelParticleCount == 0)
                {
                    continue;
                }
                std::int64_t* gridLevelCellHashes = sortedCellHashes + gridLevel.sortedParticleRowBegin;
                const int* gridLevelParticleIndices = particleIndicesByGridLevel + gridLevel.sortedParticleRowBegin;
                int* sortedGridLevelParticleIndices = sortedParticleIndices + gridLevel.sortedParticleRowBegin;
                const int particleBlockCount = computeBlockCount(gridLevelParticleCount);
                hashKernel<<<particleBlockCount, k_threadsPerBlock, 0, stream>>>(
                    unsortedCellHashes,
                    gridLevelParticleIndices, particlePositions,
                    minimumBoundary, domainLength, periodicAxes, gridLevel);

                const auto& cellCountsPerAxis = gridLevel.cellCountsPerAxis;
                const std::int64_t maxCellHash = spatialGridCellHash(
                    cellCountsPerAxis, cellCountsPerAxis[0] - 1, cellCountsPerAxis[1] - 1, cellCountsPerAxis[2] - 1);
                int cellHashBitCount = 1;
                for (std::int64_t remainingHashBits = maxCellHash >> 1; remainingHashBits > 0;
                     remainingHashBits >>= 1)
                {
                    ++cellHashBitCount;
                }
                const auto launchSortParticlesByCellHash = [&](std::size_t& workspaceBytes, void* workspace)
                {
                    // Stable sorting keeps equal hashes in the original particle index order from build().
                    throwOnCudaError(cub::DeviceRadixSort::SortPairs(
                        workspace, workspaceBytes,
                        unsortedCellHashes, gridLevelCellHashes,
                        gridLevelParticleIndices, sortedGridLevelParticleIndices,
                        gridLevelParticleCount, 0, cellHashBitCount, stream));
                };
                const auto launchSelectOccupiedCells = [&](std::size_t& workspaceBytes, void* workspace)
                {
                    // The first sorted row of each distinct hash is its global begin offset.
                    throwOnCudaError(cub::DeviceSelect::UniqueByKey(
                        workspace, workspaceBytes,
                        gridLevelCellHashes, thrust::make_counting_iterator(gridLevel.sortedParticleRowBegin),
                        cellHashes + gridLevel.cellRowBegin, cellBeginSortedParticleRows + gridLevel.cellRowBegin,
                        deviceOccupiedCellCounts + gridLevelIndex, gridLevelParticleCount, stream));
                };
                std::size_t sortWorkspaceBytes{}, selectWorkspaceBytes{};
                launchSortParticlesByCellHash(sortWorkspaceBytes, nullptr);
                launchSelectOccupiedCells(selectWorkspaceBytes, nullptr);
                const auto workspace = allocateDeviceBufferOnStream(
                    std::max(sortWorkspaceBytes, selectWorkspaceBytes),
                    stream);
                launchSortParticlesByCellHash(sortWorkspaceBytes, workspace.get());
                launchSelectOccupiedCells(selectWorkspaceBytes, workspace.get());
                finishSparseCellRangesKernel<<<particleBlockCount, k_threadsPerBlock, 0, stream>>>(
                    deviceCells, gridLevel, deviceOccupiedCellCounts + gridLevelIndex);
            }

            int hostOccupiedCellCounts[SpatialGridStorage::k_maximumGridLevelCount]{};
            throwOnCudaError(cudaMemcpyAsync(
                hostOccupiedCellCounts, deviceOccupiedCellCounts,
                gridLevelCount * sizeof(int), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaStreamSynchronize(stream));
            for (int gridLevelIndex = 0; gridLevelIndex < gridLevelCount; ++gridLevelIndex)
            {
                auto& gridLevel = gridLevels[gridLevelIndex];
                gridLevel.cellRowEnd = gridLevel.cellRowBegin + hostOccupiedCellCounts[gridLevelIndex];
            }
        }
    } // namespace

    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& sphereGrid,
        const SphereStorage& spheres,
        cudaStream_t stream)
    {
        launchUpdateParticleGridCellMapping(sphereGrid, spheres, {}, {}, stream);
    }

    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetGrid,
        const LevelSetParticleStorage& levelSetParticles,
        cudaStream_t stream)
    {
        launchUpdateParticleGridCellMapping(levelSetGrid, levelSetParticles, {}, {}, stream);
    }

    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& sphereGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream)
    {
        const auto particlePositions = spheres.device<PointMass::PositionField>();
        const auto particleIndicesByGridLevel =
            sphereGrid.particleIndicesByGridLevel_.device<SortedGridParticle::ParticleIndexField>();
        launchUpdateParticleGridCellMapping(
            sphereGrid.cells_, sphereGrid.sortedParticles_, sphereGrid.gridLevels_,
            sphereGrid,
            particleIndicesByGridLevel.data, particlePositions.data, domainLength, periodicAxes, stream);
    }

    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetGrid,
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream)
    {
        const auto particlePositions = levelSetParticles.device<PointMass::PositionField>();
        const auto particleIndicesByGridLevel =
            levelSetGrid.particleIndicesByGridLevel_.device<SortedGridParticle::ParticleIndexField>();
        launchUpdateParticleGridCellMapping(
            levelSetGrid.cells_, levelSetGrid.sortedParticles_, levelSetGrid.gridLevels_,
            levelSetGrid,
            particleIndicesByGridLevel.data, particlePositions.data, domainLength, periodicAxes, stream);
    }
} // namespace fundem
