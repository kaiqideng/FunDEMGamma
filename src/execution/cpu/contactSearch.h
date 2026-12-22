/// @file contactSearch.h
#pragma once

#include "geometry/storage/GeometryStorage.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "interaction/storage/SphereRelatedVerletStorage.h"
#include "math/FixedArray.h"
#include "math/Indexing.h"
#include "spatialGrid/storage/SpatialGridStorage.h"

#include <algorithm>
#include <array>
#include <cstdint>

namespace fundem
{
    /// Finds each host sphere pair once using the spatial cell mapping for the current host positions.
    /// @param[in,out] interactions Host ranges built for the current spheres and previous contact histories.
    /// @return Number of active contacts.
    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereSpatialGrid);

    /// Finds host sphere pairs using their closest periodic images.
    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes);

    /// Invalidates the sphere candidate table when two distinct centers have exhausted its skin.
    void launchCheckSphereSphereVerletNeighbors(
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        Real particleVerletSkin);

    /// Searches after the solver's cache check. Direct searches and rebuilds require a current spatial grid.
    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real particleVerletSkin);

    /// Detects host sphere contacts from buffered candidates and current sphere positions.
    /// Reset storage for the sphere count and invalidate it before changing the skin or spatial grid topology.
    /// With zero skin, the input mapping must already describe the current sphere positions.
    /// @param[in,out] interactions Current contact rows and previous contact histories.
    /// @param[in,out] verletNeighbors Buffered pair indices, ranges and reference positions.
    /// @param[in,out] sphereSpatialGrid Sphere spatial grid remapped at each buffered rebuild.
    /// @param spheres Current spheres in original index order.
    /// @param domainLength Period lengths [m].
    /// @param periodicAxes Axes using closest periodic images.
    /// @param particleVerletSkin Neighbor buffer, or zero for an unbuffered search [m].
    /// @return Number of active contacts.
    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        SpatialGridStorage& sphereSpatialGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real particleVerletSkin);

    /// Samples each sphere center against candidate host level sets, with the sphere as master.
    /// @param[in,out] interactions Separate host sphere-to-level-set batch with one range per sphere.
    /// @return Number of active contacts.
    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid);

    /// Samples host sphere centers against their closest periodic level-set images.
    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes);

    /// Invalidates the mixed candidate table when the combined center motion consumes a positive skin.
    /// Call after updating the two populations' positions and before deciding whether to remap the shared spatial grid.
    void launchCheckSphereLevelSetVerletNeighbors(
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        Real particleVerletSkin);

    /// Searches sphere-to-level-set contacts after checking the candidate cache.
    /// @param[in,out] interactions Receives contacts and owner ranges for the current poses.
    /// @param[in,out] verletNeighbors Candidate storage reset for both populations, unused for a zero skin.
    /// @param levelSetParticleSpatialGrid Current for direct searches and cache rebuilds.
    /// @param particleVerletSkin Buffer for level-set bounding spheres [m], or zero for a direct spatial search.
    /// @return Number of active contacts.
    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real particleVerletSkin);

    /// Finds host particle candidates and samples each master's nodes against the candidate distance fields.
    /// @param[in,out] interactions Host batch built for the current particle-to-geometry bindings.
    /// @return Number of active nodal contacts.
    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid);

    /// Samples each host level-set pair with one periodic image shared by all its nodes.
    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes);

    /// Invalidates consumed particle and surface-node buffers before the solver updates the spatial grid.
    /// Use for a positive particle skin after prescribed motion and before the prepared search.
    void launchCheckLevelSetParticleVerletNeighbors(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin);

    /// Searches after the cache check, sharing the spatial grid with the sphere-to-level-set query.
    /// Direct searches and invalid particle caches require a current mapping. Node rebuilds use the cached pairs.
    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin);

    /// Detects host contacts using buffered LevelSetParticle neighbors and the current poses.
    /// Invalidate both candidate caches before changing the skins or the spatial grid topology.
    /// @param[in,out] interactions Candidate caches, current contacts and previous histories.
    /// @param levelSetParticles Current host particle poses.
    /// @param geometries Geometry and signed-distance tables.
    /// @param levelSetParticleSpatialGrid Spatial grid mapped for each particle-cache rebuild.
    /// @param domainLength Period lengths [m].
    /// @param periodicAxes Axes using closest periodic images.
    /// @param particleVerletSkin Buffer for the particle-neighbor cache [m].
    /// @param surfaceNodeVerletSkin Buffer for the surface-node cache, or zero to visit every eligible node [m].
    /// @return Number of active nodal contacts.
    int launchSearchLevelSetParticleVerletContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin);

    /// Returns the first spatial grid level to query for the mobile particle's physical bounding radius.
    int findFirstSpatialGridLevelIndex(const SpatialGridStorage& spatialGrid, Real masterBoundingRadius);

    namespace detail
    {
        /// Visits candidates in the occupied spatial cells of one grid level in ascending hash order.
        /// @tparam t_visitCandidate Callable accepting one original particle index.
        template <class t_visitCandidate>
        void visitSpatialGridLevelCandidates(
            const SpatialGridStorage& spatialGrid,
            const SpatialGridStorage::GridLevel& spatialGridLevel,
            const Vec3& spatialQueryPosition,
            const t_visitCandidate& visitCandidate,
            Real masterSearchRadius,
            int spatialCellRowEnd)
        {
            if (spatialGridLevel.sortedParticleRowBegin_ == spatialGridLevel.sortedParticleRowEnd_ ||
                spatialCellRowEnd == spatialGridLevel.cellRowBegin_)
            {
                return;
            }
            const auto& spatialCells = spatialGrid.cells();
            const auto& sortedParticles = spatialGrid.sortedParticles();
            const auto& spatialCellCountsPerAxis = spatialGridLevel.cellCountsPerAxis_;
            int minimumSpatialCellCoordinates[3], maximumSpatialCellCoordinates[3];
            const auto spatialXScanlineCount = computeSpatialGridSearchBounds(
                minimumSpatialCellCoordinates, maximumSpatialCellCoordinates,
                spatialQueryPosition, spatialGrid.minimumBoundary(),
                spatialGridLevel.inverseCellSize_, spatialCellCountsPerAxis,
                masterSearchRadius + spatialGridLevel.maximumSearchRadius_);

            const auto visitSpatialCell = [&](const GridCell& spatialCell)
            {
                for (int sortedParticleRow = spatialCell.sortedParticleRowBegin();
                     sortedParticleRow < spatialCell.sortedParticleRowEnd(); ++sortedParticleRow)
                {
                    visitCandidate(sortedParticles.host(sortedParticleRow).particleIndex());
                }
            };
            const GridCell* spatialCellsBegin = &spatialCells.host(spatialGridLevel.cellRowBegin_);
            const GridCell* spatialCellsEnd = spatialCellsBegin + (spatialCellRowEnd - spatialGridLevel.cellRowBegin_);
            if (spatialXScanlineCount > spatialCellsEnd - spatialCellsBegin)
            {
                for (const GridCell* spatialCell = spatialCellsBegin; spatialCell != spatialCellsEnd; ++spatialCell)
                {
                    if (isSpatialCellInSearchBounds(
                        minimumSpatialCellCoordinates, maximumSpatialCellCoordinates,
                        spatialCellCountsPerAxis, spatialCell->cellHash()))
                    {
                        visitSpatialCell(*spatialCell);
                    }
                }
                return;
            }

            // X runs fastest in the spatial hash. Every new scanline starts after the previous one.
            const GridCell* matchingSpatialCell = spatialCellsBegin;
            for (int spatialCellZ = minimumSpatialCellCoordinates[2];
                 spatialCellZ <= maximumSpatialCellCoordinates[2]; ++spatialCellZ)
            {
                for (int spatialCellY = minimumSpatialCellCoordinates[1];
                     spatialCellY <= maximumSpatialCellCoordinates[1]; ++spatialCellY)
                {
                    const auto firstSpatialCellHash = spatialGridCellHash(
                        spatialCellCountsPerAxis, minimumSpatialCellCoordinates[0], spatialCellY, spatialCellZ);
                    const auto lastSpatialCellHash =
                        firstSpatialCellHash + (maximumSpatialCellCoordinates[0] - minimumSpatialCellCoordinates[0]);
                    matchingSpatialCell = std::lower_bound(
                        matchingSpatialCell, spatialCellsEnd, firstSpatialCellHash,
                        [](const GridCell& spatialCell, std::int64_t targetSpatialCellHash)
                        {
                            return spatialCell.cellHash() < targetSpatialCellHash;
                        });
                    while (matchingSpatialCell != spatialCellsEnd &&
                           matchingSpatialCell->cellHash() <= lastSpatialCellHash)
                    {
                        visitSpatialCell(*matchingSpatialCell);
                        ++matchingSpatialCell;
                    }
                    if (matchingSpatialCell == spatialCellsEnd)
                    {
                        return;
                    }
                }
            }
        }
    } // namespace detail

    /// Visits candidates from the current host mapping in spatial grid level and cell hash order.
    /// The search radius is extended by each target level's largest conservative particle radius.
    /// @tparam t_visitCandidate Callable accepting one original particle index.
    template <class t_visitCandidate>
    void visitGridCandidates(
        const SpatialGridStorage& spatialGrid,
        const Vec3& spatialQueryPosition,
        const t_visitCandidate& visitCandidate,
        Real masterSearchRadius,
        int firstSpatialGridLevelIndex)
    {
        for (int spatialGridLevelIndex = firstSpatialGridLevelIndex;
             spatialGridLevelIndex < spatialGrid.gridLevelCount(); ++spatialGridLevelIndex)
        {
            const auto& spatialGridLevel = spatialGrid.gridLevel(spatialGridLevelIndex);
            detail::visitSpatialGridLevelCandidates(
                spatialGrid, spatialGridLevel, spatialQueryPosition, visitCandidate,
                masterSearchRadius, spatialGridLevel.cellRowEnd_);
        }
    }

    /// Snapshots host spatial cell range ends for external callers that pass explicit bounds.
    std::array<int, SpatialGridStorage::k_maximumGridLevelCount> cellRowEndsByGridLevelHost(
        const SpatialGridStorage& spatialGrid);

    /// Visits candidates up to the supplied occupied cell end of each level for existing host clients.
    /// @tparam t_visitCandidate Callable accepting one original particle index.
    template <class t_visitCandidate>
    void visitGridCandidates(
        const SpatialGridStorage& spatialGrid,
        const Vec3& spatialQueryPosition,
        const std::array<int, SpatialGridStorage::k_maximumGridLevelCount>& cellRowEndsBySpatialGridLevel,
        const t_visitCandidate& visitCandidate,
        Real masterSearchRadius,
        int firstSpatialGridLevelIndex)
    {
        for (int spatialGridLevelIndex = firstSpatialGridLevelIndex;
             spatialGridLevelIndex < spatialGrid.gridLevelCount(); ++spatialGridLevelIndex)
        {
            detail::visitSpatialGridLevelCandidates(
                spatialGrid, spatialGrid.gridLevel(spatialGridLevelIndex), spatialQueryPosition, visitCandidate,
                masterSearchRadius, cellRowEndsBySpatialGridLevel[spatialGridLevelIndex]);
        }
    }
} // namespace fundem
