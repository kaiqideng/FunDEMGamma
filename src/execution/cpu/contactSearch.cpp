/// @file contactSearch.cpp
#include "contactSearchInternal.h"

#include <exception>

namespace fundem
{
    int findFirstSpatialGridLevelIndex(const SpatialGridStorage& spatialGrid, Real masterBoundingRadius)
    {
        const Real masterDiameter = 2 * masterBoundingRadius;
        int spatialGridLevelIndex = 0;
        while (spatialGridLevelIndex + 1 < spatialGrid.gridLevelCount() &&
               !spatialGrid.gridLevel(spatialGridLevelIndex + 1).isFixedParticleGridLevel_ &&
               masterDiameter > spatialGrid.gridLevel(spatialGridLevelIndex).maximumParticleDiameter_)
        {
            ++spatialGridLevelIndex;
        }
        return spatialGridLevelIndex;
    }

    namespace detail
    {
        int computeSearchBlockCount(int searchOwnerCount)
        {
#ifdef _OPENMP
            // Several contiguous blocks per worker let dense regions be distributed dynamically.
            const auto maximumWorkerCount = static_cast<std::size_t>(omp_get_max_threads());
            if (maximumWorkerCount > 1)
            {
                return static_cast<int>(std::min<std::size_t>(searchOwnerCount, 4 * maximumWorkerCount));
            }
#endif
            return searchOwnerCount > 0 ? 1 : 0;
        }

        void launchSearchBlocks(
            const std::function<void(int, int, int)>& searchBlock,
            int searchOwnerCount,
            int searchBlockCount)
        {
            if (searchBlockCount == 0)
            {
                return;
            }
            if (searchBlockCount == 1)
            {
                searchBlock(0, 0, searchOwnerCount);
                return;
            }
            std::vector<std::exception_ptr> blockExceptions(searchBlockCount);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(searchBlockCount, omp_get_max_threads()))
#endif
            for (int blockIndex = 0; blockIndex < searchBlockCount; ++blockIndex)
            {
                // The empty search returned above. Blocks partition original rows in ascending order.
                const int firstOwnerIndex = static_cast<int>(
                    static_cast<std::size_t>(searchOwnerCount) * blockIndex / searchBlockCount);
                const int ownerEndIndex = static_cast<int>(
                    static_cast<std::size_t>(searchOwnerCount) * (blockIndex + 1) / searchBlockCount);
                try
                {
                    searchBlock(blockIndex, firstOwnerIndex, ownerEndIndex);
                }
                catch (...)
                {
                    // Allocation failures must leave the OpenMP region before propagating to the caller.
                    blockExceptions[blockIndex] = std::current_exception();
                }
            }
            for (const auto& blockException : blockExceptions)
            {
                if (blockException)
                {
                    std::rethrow_exception(blockException);
                }
            }
        }
    } // namespace detail

    std::array<int, SpatialGridStorage::k_maximumGridLevelCount> cellRowEndsByGridLevelHost(
        const SpatialGridStorage& spatialGrid)
    {
        std::array<int, SpatialGridStorage::k_maximumGridLevelCount> cellRowEndsBySpatialGridLevel{};
        for (int spatialGridLevelIndex = 0;
             spatialGridLevelIndex < spatialGrid.gridLevelCount(); ++spatialGridLevelIndex)
        {
            cellRowEndsBySpatialGridLevel[spatialGridLevelIndex] = spatialGrid.cellRowEndHost(spatialGridLevelIndex);
        }
        return cellRowEndsBySpatialGridLevel;
    }
} // namespace fundem
