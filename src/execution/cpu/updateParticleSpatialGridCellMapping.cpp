/// @file updateParticleSpatialGridCellMapping.cpp
#include "updateParticleSpatialGridCellMapping.h"

#include "execution/sharedCore/periodicBoundary.h"
#include "math/Indexing.h"

#include <algorithm>

namespace fundem
{
    namespace
    {
        /// Builds the host mapping from current positions within the spatial grid levels assigned by build().
        /// @tparam t_periodic Wrap enabled axes before computing each particle's spatial cell hash.
        /// @tparam t_particleStorage Sphere or level-set table with current host positions.
        /// @param[in,out] spatialCells Spatial cell bounds in sorted particle row order.
        /// @param[in,out] sortedParticles Per-level particle indices sorted by cell hash and original index.
        /// @param[in,out] spatialGridLevels Spatial grid levels with occupied ranges updated for the host mapping.
        template <bool t_periodic, class t_particleStorage>
        void launchUpdateParticleSpatialGridCellMapping(
            GridCellStorage& spatialCells,
            SortedGridParticleStorage& sortedParticles,
            SpatialGridStorage::GridLevel (&spatialGridLevels)[SpatialGridStorage::k_maximumGridLevelCount],
            const SpatialGridStorage& spatialGrid,
            const t_particleStorage& particles,
            const Vec3& domainLength,
            const FixedArray<bool, 3>& periodicAxes)
        {
            const Vec3& minimumBoundary = spatialGrid.minimumBoundary();
            const int spatialGridLevelCount = spatialGrid.gridLevelCount();
            for (int spatialGridLevelIndex = 0; spatialGridLevelIndex < spatialGridLevelCount; ++spatialGridLevelIndex)
            {
                auto& spatialGridLevel = spatialGridLevels[spatialGridLevelIndex];
                const int sortedParticleRowBegin = spatialGridLevel.sortedParticleRowBegin_;
                const int sortedParticleRowEnd = spatialGridLevel.sortedParticleRowEnd_;
                int nextOccupiedSpatialCellRow = spatialGridLevel.cellRowBegin_;
                if (sortedParticleRowBegin < sortedParticleRowEnd)
                {
                    auto* sortedParticlesInSpatialGridLevel = &sortedParticles.host(sortedParticleRowBegin);
                    const int particleCountInSpatialGridLevel = sortedParticleRowEnd - sortedParticleRowBegin;
                    // build() assigns -1 to every unmapped row, so the first pass always sorts.
                    bool hasSpatialCellChanges = false;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|| : hasSpatialCellChanges) if(particleCountInSpatialGridLevel >= 1024)
#endif
                    for (int particleOffsetInSpatialGridLevel = 0; particleOffsetInSpatialGridLevel < particleCountInSpatialGridLevel;
                         ++particleOffsetInSpatialGridLevel)
                    {
                        auto& sortedParticle = sortedParticlesInSpatialGridLevel[particleOffsetInSpatialGridLevel];
                        Vec3 particlePosition = particles.host(sortedParticle.particleIndex()).position();
                        if constexpr (t_periodic)
                        {
                            particlePosition = wrapPeriodicPosition(
                                particlePosition, minimumBoundary, domainLength, periodicAxes);
                        }
                        const auto currentSpatialCellHash = computeParticleSpatialCellHash(
                            particlePosition, minimumBoundary,
                            spatialGridLevel.inverseCellSize_, spatialGridLevel.cellCountsPerAxis_);
                        if (currentSpatialCellHash != sortedParticle.cellHash())
                        {
                            sortedParticle.setCellHash(currentSpatialCellHash);
                            hasSpatialCellChanges = true;
                        }
                    }
                    if (!hasSpatialCellChanges)
                    {
                        continue;
                    }
                    std::sort(
                        sortedParticlesInSpatialGridLevel, sortedParticlesInSpatialGridLevel + particleCountInSpatialGridLevel,
                        [](const SortedGridParticle& leftParticle, const SortedGridParticle& rightParticle)
                        {
                            if (leftParticle.cellHash() == rightParticle.cellHash())
                            {
                                return leftParticle.particleIndex() < rightParticle.particleIndex();
                            }
                            return leftParticle.cellHash() < rightParticle.cellHash();
                        });
                    for (int spatialCellParticleBeginOffset = 0;
                         spatialCellParticleBeginOffset < particleCountInSpatialGridLevel;)
                    {
                        const auto spatialCellHash = sortedParticlesInSpatialGridLevel[spatialCellParticleBeginOffset].cellHash();
                        int spatialCellParticleEndOffset = spatialCellParticleBeginOffset + 1;
                        while (spatialCellParticleEndOffset < particleCountInSpatialGridLevel &&
                               sortedParticlesInSpatialGridLevel[spatialCellParticleEndOffset].cellHash() == spatialCellHash)
                        {
                            ++spatialCellParticleEndOffset;
                        }
                        auto& spatialCell = spatialCells.host(nextOccupiedSpatialCellRow++);
                        spatialCell.setCellHash(spatialCellHash);
                        spatialCell.setSortedParticleRowBegin(sortedParticleRowBegin + spatialCellParticleBeginOffset);
                        spatialCell.setSortedParticleRowEnd(sortedParticleRowBegin + spatialCellParticleEndOffset);
                        spatialCellParticleBeginOffset = spatialCellParticleEndOffset;
                    }
                }
                // Clear previously occupied rows after the new occupied range.
                for (int vacatedSpatialCellRow = nextOccupiedSpatialCellRow;
                     vacatedSpatialCellRow < sortedParticleRowEnd &&
                     spatialCells.host(vacatedSpatialCellRow).cellHash() >= 0;
                     ++vacatedSpatialCellRow)
                {
                    spatialCells.host(vacatedSpatialCellRow) = GridCell{};
                }
                spatialGridLevel.cellRowEnd_ = nextOccupiedSpatialCellRow;
            }
        }
    } // namespace

    void launchUpdateParticleSpatialGridCellMapping(
        SpatialGridStorage& sphereSpatialGrid,
        const SphereStorage& spheres)
    {
        launchUpdateParticleSpatialGridCellMapping(sphereSpatialGrid, spheres, {}, {});
    }

    void launchUpdateParticleSpatialGridCellMapping(
        SpatialGridStorage& levelSetParticleSpatialGrid,
        const LevelSetParticleStorage& levelSetParticles)
    {
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, levelSetParticles, {}, {});
    }

    void launchUpdateParticleSpatialGridCellMapping(
        SpatialGridStorage& sphereSpatialGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes)
    {
#if FUNDEMGAMMA_HAS_CUDA
        sphereSpatialGrid.cells_.invalidateRowsDevice();
        sphereSpatialGrid.sortedParticles_.invalidateRowsDevice();
#endif
        const auto launchSpatialGridCellMapping = hasPeriodicAxes(periodicAxes)
            ? launchUpdateParticleSpatialGridCellMapping<true, SphereStorage>
            : launchUpdateParticleSpatialGridCellMapping<false, SphereStorage>;
        launchSpatialGridCellMapping(
            sphereSpatialGrid.cells_, sphereSpatialGrid.sortedParticles_, sphereSpatialGrid.gridLevels_,
            sphereSpatialGrid, spheres, domainLength, periodicAxes);
    }

    void launchUpdateParticleSpatialGridCellMapping(
        SpatialGridStorage& levelSetParticleSpatialGrid,
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes)
    {
#if FUNDEMGAMMA_HAS_CUDA
        levelSetParticleSpatialGrid.cells_.invalidateRowsDevice();
        levelSetParticleSpatialGrid.sortedParticles_.invalidateRowsDevice();
#endif
        launchUpdateLevelSetParticleSpatialGridCellMappingHost(
            levelSetParticleSpatialGrid, levelSetParticles, domainLength, periodicAxes);
    }

    void launchUpdateLevelSetParticleSpatialGridCellMappingHost(
        SpatialGridStorage& levelSetParticleSpatialGrid,
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes)
    {
        const auto launchSpatialGridCellMapping = hasPeriodicAxes(periodicAxes)
            ? launchUpdateParticleSpatialGridCellMapping<true, LevelSetParticleStorage>
            : launchUpdateParticleSpatialGridCellMapping<false, LevelSetParticleStorage>;
        launchSpatialGridCellMapping(
            levelSetParticleSpatialGrid.cells_, levelSetParticleSpatialGrid.sortedParticles_,
            levelSetParticleSpatialGrid.gridLevels_,
            levelSetParticleSpatialGrid, levelSetParticles, domainLength, periodicAxes);
    }
} // namespace fundem
