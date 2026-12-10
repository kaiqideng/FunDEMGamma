/// @file updateParticleGridCellMapping.cpp
#include "updateParticleGridCellMapping.h"

#include "execution/sharedCore/periodicBoundary.h"
#include "math/Indexing.h"

#include <algorithm>

namespace fundem
{
    namespace
    {
        /// Builds the host mapping from current positions within the grid levels assigned by build().
        /// @tparam t_periodic Wrap enabled axes before computing each particle cell hash.
        /// @tparam t_particleStorage Sphere or level-set table with current host positions.
        /// @param[in,out] cells Cell bounds in sorted particle row order.
        /// @param[in,out] sortedParticles Per-level particle indices sorted by cell hash and original index.
        /// @param[in,out] gridLevels Grid levels with occupied ranges updated for the host mapping.
        template <bool t_periodic, class t_particleStorage>
        void launchUpdateParticleGridCellMapping(
            GridCellStorage& cells,
            SortedGridParticleStorage& sortedParticles,
            SpatialGridStorage::GridLevel (&gridLevels)[SpatialGridStorage::k_maximumGridLevelCount],
            const SpatialGridStorage& grid,
            const t_particleStorage& particles,
            const Vec3& domainLength,
            const FixedArray<bool, 3>& periodicAxes)
        {
#if FUNDEMGAMMA_HAS_CUDA
            cells.invalidateRowsDevice();
            sortedParticles.invalidateRowsDevice();
#endif
            const Vec3& minimumBoundary = grid.minimumBoundary();
            const int gridLevelCount = grid.gridLevelCount();
            for (int gridLevelIndex = 0; gridLevelIndex < gridLevelCount; ++gridLevelIndex)
            {
                auto& gridLevel = gridLevels[gridLevelIndex];
                const int gridLevelParticleRowBegin = gridLevel.sortedParticleRowBegin;
                const int gridLevelParticleRowEnd = gridLevel.sortedParticleRowEnd;
                int nextSparseCellRow = gridLevel.cellRowBegin;
                if (gridLevelParticleRowBegin < gridLevelParticleRowEnd)
                {
                    auto* gridLevelParticles = &sortedParticles.host(gridLevelParticleRowBegin);
                    const int gridLevelParticleCount = gridLevelParticleRowEnd - gridLevelParticleRowBegin;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gridLevelParticleCount >= 1024)
#endif
                    for (int gridLevelParticleRow = 0; gridLevelParticleRow < gridLevelParticleCount;
                         ++gridLevelParticleRow)
                    {
                        auto& sortedParticle = gridLevelParticles[gridLevelParticleRow];
                        Vec3 position = particles.host(sortedParticle.particleIndex()).position();
                        if constexpr (t_periodic)
                        {
                            position = wrapPeriodicPosition(position, minimumBoundary, domainLength, periodicAxes);
                        }
                        sortedParticle.setCellHash(computeParticleCellHash(
                            position, minimumBoundary, gridLevel.inverseCellSize, gridLevel.cellCountsPerAxis));
                    }
                    std::sort(
                        gridLevelParticles, gridLevelParticles + gridLevelParticleCount,
                        [](const SortedGridParticle& leftParticle, const SortedGridParticle& rightParticle)
                        {
                            if (leftParticle.cellHash() == rightParticle.cellHash())
                            {
                                return leftParticle.particleIndex() < rightParticle.particleIndex();
                            }
                            return leftParticle.cellHash() < rightParticle.cellHash();
                        });
                    for (int cellParticleBeginOffset = 0; cellParticleBeginOffset < gridLevelParticleCount;)
                    {
                        const auto cellHash = gridLevelParticles[cellParticleBeginOffset].cellHash();
                        int cellParticleEndOffset = cellParticleBeginOffset + 1;
                        while (cellParticleEndOffset < gridLevelParticleCount &&
                               gridLevelParticles[cellParticleEndOffset].cellHash() == cellHash)
                        {
                            ++cellParticleEndOffset;
                        }
                        auto& cell = cells.host(nextSparseCellRow++);
                        cell.setCellHash(cellHash);
                        cell.setSortedParticleRowBegin(gridLevelParticleRowBegin + cellParticleBeginOffset);
                        cell.setSortedParticleRowEnd(gridLevelParticleRowBegin + cellParticleEndOffset);
                        cellParticleBeginOffset = cellParticleEndOffset;
                    }
                }
                // Clear previously occupied rows after the new occupied range.
                for (int vacatedCellRow = nextSparseCellRow;
                     vacatedCellRow < gridLevelParticleRowEnd && cells.host(vacatedCellRow).cellHash() >= 0;
                     ++vacatedCellRow)
                {
                    cells.host(vacatedCellRow) = GridCell{};
                }
                gridLevel.cellRowEnd = nextSparseCellRow;
            }
        }
    } // namespace

    void launchUpdateParticleGridCellMapping(SpatialGridStorage& sphereGrid, const SphereStorage& spheres)
    {
        launchUpdateParticleGridCellMapping<false>(
            sphereGrid.cells_, sphereGrid.sortedParticles_, sphereGrid.gridLevels_,
            sphereGrid, spheres, {}, {});
    }

    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetGrid,
        const LevelSetParticleStorage& levelSetParticles)
    {
        launchUpdateParticleGridCellMapping<false>(
            levelSetGrid.cells_, levelSetGrid.sortedParticles_, levelSetGrid.gridLevels_,
            levelSetGrid, levelSetParticles, {}, {});
    }

    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& sphereGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes)
    {
        launchUpdateParticleGridCellMapping<true>(
            sphereGrid.cells_, sphereGrid.sortedParticles_, sphereGrid.gridLevels_,
            sphereGrid, spheres, domainLength, periodicAxes);
    }

    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetGrid,
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes)
    {
        launchUpdateParticleGridCellMapping<true>(
            levelSetGrid.cells_, levelSetGrid.sortedParticles_, levelSetGrid.gridLevels_,
            levelSetGrid, levelSetParticles, domainLength, periodicAxes);
    }
} // namespace fundem
