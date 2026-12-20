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
        auto allocateBufferOnStreamDevice(std::size_t bufferBytes, cudaStream_t stream)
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

        /// Stably sorts particles within each spatial grid level and rebuilds the device mapping for current positions.
        /// @param[in,out] spatialCells Spatial cell hashes and sorted particle ranges.
        /// @param[in,out] sortedParticles Particle-index and hash tables updated on stream.
        /// @param[in,out] spatialGridLevels Spatial grid level ranges and occupied cell ends.
        /// @param particleIndicesInSpatialGridLevelOrder Flat input indexed by each spatial grid level's row range.
        /// @param stream Stream ordering GPU work and the readback of occupied cell counts.
        void launchUpdateParticleGridCellMapping(
            GridCellStorage& spatialCells,
            SortedGridParticleStorage& sortedParticles,
            SpatialGridStorage::GridLevel (&spatialGridLevels)[SpatialGridStorage::k_maximumGridLevelCount],
            const SpatialGridStorage& spatialGrid,
            const int* particleIndicesInSpatialGridLevelOrder,
            const Vec3* particlePositions,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            cudaStream_t stream)
        {
            const Vec3& minimumBoundary = spatialGrid.minimumBoundary();
            const auto spatialCellHashKernel = hasPeriodicAxes(periodicAxes)
                ? computeParticleSpatialCellHashesKernel<true> : computeParticleSpatialCellHashesKernel<false>;
            const int spatialGridLevelCount = spatialGrid.gridLevelCount();
            const auto deviceSpatialCells = spatialCells.device();
            const auto deviceSortedParticles = sortedParticles.device();
            if (deviceSortedParticles.size_ == 0)
            {
                return;
            }

            int maximumParticlesPerSpatialGridLevel = 0;
            for (int spatialGridLevelIndex = 0; spatialGridLevelIndex < spatialGridLevelCount; ++spatialGridLevelIndex)
            {
                const auto& spatialGridLevel = spatialGridLevels[spatialGridLevelIndex];
                const int spatialGridLevelParticleCount =
                    spatialGridLevel.sortedParticleRowEnd_ - spatialGridLevel.sortedParticleRowBegin_;
                maximumParticlesPerSpatialGridLevel = std::max(
                    maximumParticlesPerSpatialGridLevel, spatialGridLevelParticleCount);
            }
            // Levels share the unsorted spatial hash buffer and keep separate occupied cell counts.
            const std::size_t mappingBufferBytes =
                static_cast<std::size_t>(maximumParticlesPerSpatialGridLevel) * sizeof(std::int64_t) +
                spatialGridLevelCount * sizeof(int);
            const auto mappingBuffer = allocateBufferOnStreamDevice(mappingBufferBytes, stream);
            auto* unsortedSpatialCellHashes = static_cast<std::int64_t*>(mappingBuffer.get());
            auto* deviceOccupiedSpatialCellCounts =
                reinterpret_cast<int*>(unsortedSpatialCellHashes + maximumParticlesPerSpatialGridLevel);
            throwOnCudaError(cudaMemsetAsync(
                deviceOccupiedSpatialCellCounts, 0, spatialGridLevelCount * sizeof(int), stream));

            std::int64_t* sortedParticleSpatialCellHashes =
                deviceSortedParticles.fieldData<SortedGridParticle::CellHashField>();
            int* sortedParticleIndices = deviceSortedParticles.fieldData<SortedGridParticle::ParticleIndexField>();
            std::int64_t* occupiedSpatialCellHashes = deviceSpatialCells.fieldData<GridCell::CellHashField>();
            int* sortedParticleRowBegins = deviceSpatialCells.fieldData<GridCell::SortedParticleRowBeginField>();
            for (int spatialGridLevelIndex = 0; spatialGridLevelIndex < spatialGridLevelCount; ++spatialGridLevelIndex)
            {
                const auto& spatialGridLevel = spatialGridLevels[spatialGridLevelIndex];
                const int spatialGridLevelParticleCount =
                    spatialGridLevel.sortedParticleRowEnd_ - spatialGridLevel.sortedParticleRowBegin_;
                if (spatialGridLevelParticleCount == 0)
                {
                    continue;
                }
                auto* sortedSpatialCellHashesForLevel =
                    sortedParticleSpatialCellHashes + spatialGridLevel.sortedParticleRowBegin_;
                const int* spatialGridLevelParticleIndices =
                    particleIndicesInSpatialGridLevelOrder + spatialGridLevel.sortedParticleRowBegin_;
                int* sortedSpatialGridLevelParticleIndices =
                    sortedParticleIndices + spatialGridLevel.sortedParticleRowBegin_;
                const int particleBlockCount = computeBlockCount(spatialGridLevelParticleCount);
                spatialCellHashKernel<<<particleBlockCount, k_threadsPerBlock, 0, stream>>>(
                    unsortedSpatialCellHashes,
                    spatialGridLevelParticleIndices, particlePositions,
                    minimumBoundary, domainLength, periodicAxes, spatialGridLevel);

                const auto& spatialCellCountsPerAxis = spatialGridLevel.cellCountsPerAxis_;
                const std::int64_t maximumSpatialCellHash = spatialGridCellHash(
                    spatialCellCountsPerAxis, spatialCellCountsPerAxis[0] - 1,
                    spatialCellCountsPerAxis[1] - 1, spatialCellCountsPerAxis[2] - 1);
                int spatialCellHashBitCount = 1;
                for (std::int64_t remainingSpatialCellHashBits = maximumSpatialCellHash >> 1;
                     remainingSpatialCellHashBits > 0;
                     remainingSpatialCellHashBits >>= 1)
                {
                    ++spatialCellHashBitCount;
                }
                const auto launchSortParticlesBySpatialCellHash = [&](std::size_t& workspaceBytes, void* workspace)
                {
                    // Stable sorting keeps equal hashes in the original particle index order from build().
                    throwOnCudaError(cub::DeviceRadixSort::SortPairs(
                        workspace, workspaceBytes,
                        unsortedSpatialCellHashes, sortedSpatialCellHashesForLevel,
                        spatialGridLevelParticleIndices, sortedSpatialGridLevelParticleIndices,
                        spatialGridLevelParticleCount, 0, spatialCellHashBitCount, stream));
                };
                const auto launchSelectOccupiedSpatialCells = [&](std::size_t& workspaceBytes, void* workspace)
                {
                    // The first sorted row of each distinct hash is its global begin offset.
                    throwOnCudaError(cub::DeviceSelect::UniqueByKey(
                        workspace, workspaceBytes,
                        sortedSpatialCellHashesForLevel,
                        thrust::make_counting_iterator(spatialGridLevel.sortedParticleRowBegin_),
                        occupiedSpatialCellHashes + spatialGridLevel.cellRowBegin_,
                        sortedParticleRowBegins + spatialGridLevel.cellRowBegin_,
                        deviceOccupiedSpatialCellCounts + spatialGridLevelIndex,
                        spatialGridLevelParticleCount, stream));
                };
                std::size_t sortWorkspaceBytes{}, selectWorkspaceBytes{};
                launchSortParticlesBySpatialCellHash(sortWorkspaceBytes, nullptr);
                launchSelectOccupiedSpatialCells(selectWorkspaceBytes, nullptr);
                const auto workspace = allocateBufferOnStreamDevice(
                    std::max(sortWorkspaceBytes, selectWorkspaceBytes),
                    stream);
                launchSortParticlesBySpatialCellHash(sortWorkspaceBytes, workspace.get());
                launchSelectOccupiedSpatialCells(selectWorkspaceBytes, workspace.get());
                finishSparseSpatialCellRangesKernel<<<particleBlockCount, k_threadsPerBlock, 0, stream>>>(
                    deviceSpatialCells, spatialGridLevel, deviceOccupiedSpatialCellCounts + spatialGridLevelIndex);
            }

            int hostOccupiedSpatialCellCounts[SpatialGridStorage::k_maximumGridLevelCount]{};
            throwOnCudaError(cudaMemcpyAsync(
                hostOccupiedSpatialCellCounts, deviceOccupiedSpatialCellCounts,
                spatialGridLevelCount * sizeof(int), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaStreamSynchronize(stream));
            for (int spatialGridLevelIndex = 0; spatialGridLevelIndex < spatialGridLevelCount; ++spatialGridLevelIndex)
            {
                auto& spatialGridLevel = spatialGridLevels[spatialGridLevelIndex];
                spatialGridLevel.cellRowEnd_ =
                    spatialGridLevel.cellRowBegin_ + hostOccupiedSpatialCellCounts[spatialGridLevelIndex];
            }
        }
    } // namespace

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
        const auto particlePositions = spheres.device<PointMass::PositionField>();
        const auto particleIndicesInSpatialGridLevelOrder =
            sphereSpatialGrid.particleIndicesInSpatialGridLevelOrder_.device();
        launchUpdateParticleGridCellMapping(
            sphereSpatialGrid.cells_, sphereSpatialGrid.sortedParticles_, sphereSpatialGrid.gridLevels_,
            sphereSpatialGrid,
            particleIndicesInSpatialGridLevelOrder.data_, particlePositions.data_, domainLength, periodicAxes, stream);
    }

    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetParticleSpatialGrid,
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream)
    {
        const auto particlePositions = levelSetParticles.device<PointMass::PositionField>();
        const auto particleIndicesInSpatialGridLevelOrder =
            levelSetParticleSpatialGrid.particleIndicesInSpatialGridLevelOrder_.device();
        launchUpdateParticleGridCellMapping(
            levelSetParticleSpatialGrid.cells_, levelSetParticleSpatialGrid.sortedParticles_,
            levelSetParticleSpatialGrid.gridLevels_,
            levelSetParticleSpatialGrid,
            particleIndicesInSpatialGridLevelOrder.data_, particlePositions.data_, domainLength, periodicAxes, stream);
    }
} // namespace fundem
