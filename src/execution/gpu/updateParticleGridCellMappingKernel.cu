/// @file updateParticleGridCellMappingKernel.cu
#include "updateParticleGridCellMappingKernel.h"

#include "data/CudaStatus.h"
#include "execution/sharedCore/periodicBoundary.h"
#include "math/Indexing.h"
#include "particle/types/PointMass.h"
#include "spatialGrid/types/GridCell.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace fundem
{
    namespace
    {
        constexpr int k_threadsPerBlock = 256;

        /// Returns the number of CUDA blocks required for a nonempty row count.
        int computeBlockCount(int rowCount)
        {
            return 1 + (rowCount - 1) / k_threadsPerBlock;
        }

        /// Computes spatial cell hashes in the saved particle order of one spatial grid level.
        /// @tparam t_periodic Wrap enabled axes before computing the spatial cell hash of each particle.
        template <bool t_periodic>
        __global__ void computeParticleSpatialCellHashesKernel(
            std::int64_t* unsortedSpatialCellHashes,
            const int* spatialGridLevelParticleIndices,
            const Vec3* particlePositions,
            Vec3 minimumBoundary,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            SpatialGridStorage::GridLevel spatialGridLevel)
        {
            const int spatialGridLevelParticleRow = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (spatialGridLevelParticleRow >=
                spatialGridLevel.sortedParticleRowEnd_ - spatialGridLevel.sortedParticleRowBegin_)
            {
                return;
            }
            const int particleIndex = spatialGridLevelParticleIndices[spatialGridLevelParticleRow];
            Vec3 position = particlePositions[particleIndex];
            if constexpr (t_periodic)
            {
                position = wrapPeriodicPosition(position, minimumBoundary, domainLength, periodicAxes);
            }
            unsortedSpatialCellHashes[spatialGridLevelParticleRow] = computeParticleSpatialCellHash(
                position, minimumBoundary, spatialGridLevel.inverseCellSize_, spatialGridLevel.cellCountsPerAxis_);
        }

        /// Completes occupied spatial cell ranges and clears unused rows in the spatial grid level.
        __global__ void finishSparseSpatialCellRangesKernel(
            GridCellStorage::DeviceView spatialCells,
            SpatialGridStorage::GridLevel spatialGridLevel,
            const int* spatialGridLevelOccupiedCellCount)
        {
            const int spatialGridLevelCellRow = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (spatialGridLevelCellRow >=
                spatialGridLevel.sortedParticleRowEnd_ - spatialGridLevel.sortedParticleRowBegin_)
            {
                return;
            }
            const int spatialCellRow = spatialGridLevel.cellRowBegin_ + spatialGridLevelCellRow;
            if (spatialGridLevelCellRow < *spatialGridLevelOccupiedCellCount)
            {
                spatialCells.get<GridCell::SortedParticleRowEndField>(spatialCellRow) =
                    spatialGridLevelCellRow + 1 == *spatialGridLevelOccupiedCellCount
                        ? spatialGridLevel.sortedParticleRowEnd_
                        : spatialCells.get<GridCell::SortedParticleRowBeginField>(spatialCellRow + 1);
            }
            else
            {
                spatialCells.get<GridCell::CellHashField>(spatialCellRow) = -1;
                spatialCells.get<GridCell::SortedParticleRowBeginField>(spatialCellRow) = -1;
                spatialCells.get<GridCell::SortedParticleRowEndField>(spatialCellRow) = -1;
            }
        }
    } // namespace

    /// Updates the mapping from the current device positions using only storage reserved by upload().
    /// @param[in,out] spatialGrid Spatial cell ranges, sorted particle rows and per-level device counts.
    /// @param stream Orders all levels so they can share the unsorted hashes and CUB workspace.
    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& spatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        const Vec3* particlePositions,
        cudaStream_t stream)
    {
        const auto spatialCellHashKernel = hasPeriodicAxes(periodicAxes)
            ? computeParticleSpatialCellHashesKernel<true> : computeParticleSpatialCellHashesKernel<false>;
        const auto spatialCells = spatialGrid.cells_.device();
        const auto* particleIndicesInSpatialGridLevelOrder =
            spatialGrid.particleIndicesInSpatialGridLevelOrder_.device().data_;
        auto* unsortedSpatialCellHashes = spatialGrid.unsortedSpatialCellHashes_.device().data_;
        auto* occupiedSpatialCellCounts = spatialGrid.occupiedSpatialCellCounts_.device().data_;
        const auto workspace = spatialGrid.spatialGridMappingWorkspace_.device();

        const int spatialGridLevelCount = spatialGrid.gridLevelCount_;
        for (int spatialGridLevelIndex = 0; spatialGridLevelIndex < spatialGridLevelCount; ++spatialGridLevelIndex)
        {
            const auto& spatialGridLevel = spatialGrid.gridLevels_[spatialGridLevelIndex];
            const int firstParticleRow = spatialGridLevel.sortedParticleRowBegin_;
            const int levelParticleCount = spatialGridLevel.sortedParticleRowEnd_ - firstParticleRow;
            if (levelParticleCount == 0)
            {
                // Empty levels retain the zero count supplied by upload().
                continue;
            }

            const int particleBlockCount = computeBlockCount(levelParticleCount);
            const auto* particleIndices = particleIndicesInSpatialGridLevelOrder + firstParticleRow;
            spatialCellHashKernel<<<particleBlockCount, k_threadsPerBlock, 0, stream>>>(
                unsortedSpatialCellHashes, particleIndices, particlePositions, spatialGrid.minimumBoundary_,
                domainLength, periodicAxes, spatialGridLevel);

            spatialGrid.launchSortAndSelectSpatialCells(spatialGridLevelIndex, workspace, stream);
            finishSparseSpatialCellRangesKernel<<<particleBlockCount, k_threadsPerBlock, 0, stream>>>(
                spatialCells, spatialGridLevel, occupiedSpatialCellCounts + spatialGridLevelIndex);
            throwOnCudaError(cudaGetLastError());
        }
    }

    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& sphereSpatialGrid,
        const SphereStorage& spheres,
        cudaStream_t stream)
    {
        launchUpdateParticleGridCellMapping(sphereSpatialGrid, spheres, {}, {}, stream);
    }

    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetParticleSpatialGrid,
        const LevelSetParticleStorage& levelSetParticles,
        cudaStream_t stream)
    {
        launchUpdateParticleGridCellMapping(levelSetParticleSpatialGrid, levelSetParticles, {}, {}, stream);
    }

    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& sphereSpatialGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream)
    {
        launchUpdateParticleGridCellMapping(
            sphereSpatialGrid, domainLength, periodicAxes, spheres.device<PointMass::PositionField>().data_, stream);
    }

    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetParticleSpatialGrid,
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream)
    {
        launchUpdateParticleGridCellMapping(
            levelSetParticleSpatialGrid, domainLength, periodicAxes,
            levelSetParticles.device<PointMass::PositionField>().data_, stream);
    }
} // namespace fundem
