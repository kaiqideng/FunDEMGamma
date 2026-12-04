/// @file contactSearch.h
#pragma once

#include "geometry/storage/GeometryStorage.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "math/Indexing.h"
#include "spatialGrid/storage/SpatialGridStorage.h"

#include <cuda/std/array>

#include <algorithm>
#include <array>
#include <cstdint>

namespace fundem
{
    /// Finds each host sphere pair once using the cell mapping for the current host positions.
    /// @param[in,out] interactions Host ranges built for the current spheres and previous contact histories.
    /// @return Number of active contacts.
    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereGrid);

    /// Finds host sphere pairs using their closest periodic images.
    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes);

    /// Samples each sphere center against candidate host level sets, with the sphere as master.
    /// @param[in,out] interactions Separate host sphere-to-level-set batch with one range per sphere.
    /// @return Number of active contacts.
    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid);

    /// Samples host sphere centers against their closest periodic level-set images.
    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes);

    /// Finds host particle candidates and samples each master's nodes against the candidate distance fields.
    /// @param[in,out] interactions Host batch built for the current particle-to-geometry bindings.
    /// @return Number of active nodal contacts.
    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid);

    /// Samples each host level-set pair with one periodic image shared by all its nodes.
    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes);

    /// Returns the first grid level to query for a mobile particle in its own grid, using its physical bounding radius.
    int findParticleSearchGridLevel(const SpatialGridStorage& grid, Real particleRadius);

    /// Gets the current host cell ranges once for a batch of candidate searches.
    std::array<int, SpatialGridStorage::k_maximumGridLevelCount> hostCellRowEndsByGridLevel(
        const SpatialGridStorage& grid);

    /// Visits original particle indices from the requested host grid levels in ascending cell-hash order.
    /// Uses the mapping produced by the last CPU update.
    /// The search radius is extended by each target level's largest conservative particle radius.
    /// @tparam t_visitCandidate Callable accepting one original particle index.
    template <class t_visitCandidate>
    void visitGridCandidates(
        const SpatialGridStorage& grid,
        const Vec3& queryPosition,
        const std::array<int, SpatialGridStorage::k_maximumGridLevelCount>& cellRowEndsByGridLevel,
        const t_visitCandidate& visitCandidate,
        Real searchRadius,
        int firstGridLevelIndex)
    {
        const auto& cells = grid.cells();
        const auto& sortedParticles = grid.sortedParticles();
        for (int gridLevelIndex = firstGridLevelIndex; gridLevelIndex < grid.gridLevelCount(); ++gridLevelIndex)
        {
            const auto& gridLevel = grid.gridLevel(gridLevelIndex);
            const int gridLevelCellRowEnd = cellRowEndsByGridLevel[gridLevelIndex];
            if (gridLevel.sortedParticleRowBegin == gridLevel.sortedParticleRowEnd ||
                gridLevelCellRowEnd == gridLevel.cellRowBegin)
            {
                continue;
            }
            const auto& cellCountsPerAxis = gridLevel.cellCountsPerAxis;
            int minimumCellCoordinates[3], maximumCellCoordinates[3];
            const auto searchCellRowCount = computeGridSearchBounds(
                minimumCellCoordinates, maximumCellCoordinates,
                queryPosition, grid.minimumBoundary(),
                gridLevel.inverseCellSize, cellCountsPerAxis,
                searchRadius + gridLevel.maximumSearchRadius);

            const auto visitCell = [&](const GridCell& cell)
            {
                for (int sortedParticleRow = cell.sortedParticleRowBegin();
                     sortedParticleRow < cell.sortedParticleRowEnd(); ++sortedParticleRow)
                {
                    visitCandidate(sortedParticles.host(sortedParticleRow).particleIndex());
                }
            };
            const GridCell* gridLevelCells = &cells.host(gridLevel.cellRowBegin);
            const GridCell* gridLevelCellsEnd = gridLevelCells + (gridLevelCellRowEnd - gridLevel.cellRowBegin);
            if (searchCellRowCount > gridLevelCellsEnd - gridLevelCells)
            {
                for (const GridCell* cell = gridLevelCells; cell != gridLevelCellsEnd; ++cell)
                {
                    if (isGridCellInSearchBounds(
                        minimumCellCoordinates, maximumCellCoordinates,
                        cellCountsPerAxis, cell->cellHash()))
                    {
                        visitCell(*cell);
                    }
                }
                continue;
            }

            for (int cellZ = minimumCellCoordinates[2]; cellZ <= maximumCellCoordinates[2]; ++cellZ)
            {
                for (int cellY = minimumCellCoordinates[1]; cellY <= maximumCellCoordinates[1]; ++cellY)
                {
                    const auto firstCellHash = spatialGridCellHash(
                        cellCountsPerAxis, minimumCellCoordinates[0], cellY, cellZ);
                    const auto lastCellHash = firstCellHash + (maximumCellCoordinates[0] - minimumCellCoordinates[0]);
                    const GridCell* cell = std::lower_bound(
                        gridLevelCells, gridLevelCellsEnd, firstCellHash,
                        [](const GridCell& cell, std::int64_t cellHash)
                        {
                            return cell.cellHash() < cellHash;
                        });
                    while (cell != gridLevelCellsEnd && cell->cellHash() <= lastCellHash)
                    {
                        visitCell(*cell);
                        ++cell;
                    }
                }
            }
        }
    }

    /// Visits candidates for a single query against the current host grid.
    /// @tparam t_visitCandidate Callable accepting one original particle index.
    template <class t_visitCandidate>
    void visitGridCandidates(
        const SpatialGridStorage& grid,
        const Vec3& queryPosition,
        const t_visitCandidate& visitCandidate,
        Real searchRadius,
        int firstGridLevelIndex)
    {
        visitGridCandidates(
            grid, queryPosition, hostCellRowEndsByGridLevel(grid),
            visitCandidate,
            searchRadius, firstGridLevelIndex);
    }
} // namespace fundem
