/// @file contactSearchDevice.h
#pragma once

#include "contactSearchKernel.h"
#include "CudaSolverGraph.h"
#include "data/CudaStatus.h"
#include "execution/sharedCore/contactDetection.h"
#include "execution/sharedCore/periodicBoundary.h"
#include "execution/sharedCore/periodicGridSearch.h"
#include "interaction/storage/SphereRelatedVerletStorage.h"
#include "math/Indexing.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>

namespace fundem
{
    inline constexpr int k_contactSearchThreadsPerBlock = 128;

    /// Returns the number of CUDA blocks required for a nonempty row count.
    inline int computeContactSearchBlockCount(int rowCount)
    {
        return 1 + (rowCount - 1) / k_contactSearchThreadsPerBlock;
    }

    /// Finds the first occupied spatial cell at or above a hash, or the exclusive end of the supplied range.
    __device__ inline int findFirstSpatialCellRowAtOrAboveHash(
        const GridCellStorage::ConstDeviceView& spatialCells,
        int spatialCellRowBegin,
        int spatialCellRowEnd,
        std::int64_t targetSpatialCellHash)
    {
        while (spatialCellRowBegin < spatialCellRowEnd)
        {
            const int middleSpatialCellRow = spatialCellRowBegin + (spatialCellRowEnd - spatialCellRowBegin) / 2;
            if (spatialCells.get<GridCell::CellHashField>(middleSpatialCellRow) < targetSpatialCellHash)
            {
                spatialCellRowBegin = middleSpatialCellRow + 1;
            }
            else
            {
                spatialCellRowEnd = middleSpatialCellRow;
            }
        }
        return spatialCellRowBegin;
    }

    /// Traverses the occupied spatial cells intersecting a query and visits their original particle indices.
    /// @tparam t_visitCandidate Device callable accepting one original particle index.
    template <class t_visitCandidate>
    __device__ void visitSpatialGridCandidates(
        const SpatialGridStorage::SpatialGridView& spatialGrid,
        const Vec3& spatialQueryPosition,
        const t_visitCandidate& visitCandidate,
        Real masterSearchRadius,
        int firstSpatialGridLevelIndex)
    {
        for (int spatialGridLevelIndex = firstSpatialGridLevelIndex;
             spatialGridLevelIndex < spatialGrid.gridLevelCount_; ++spatialGridLevelIndex)
        {
            const auto& spatialGridLevel = spatialGrid.gridLevels_[spatialGridLevelIndex];
            if (spatialGridLevel.sortedParticleRowBegin_ == spatialGridLevel.sortedParticleRowEnd_)
            {
                continue;
            }
            const int occupiedSpatialCellCount = spatialGrid.occupiedSpatialCellCounts_[spatialGridLevelIndex];
            const int spatialCellRowEnd = spatialGridLevel.cellRowBegin_ + occupiedSpatialCellCount;
            const auto& spatialCellCountsPerAxis = spatialGridLevel.cellCountsPerAxis_;
            int minimumSpatialCellCoordinates[3], maximumSpatialCellCoordinates[3];
            const auto spatialXScanlineCount = computeSpatialGridSearchBounds(
                minimumSpatialCellCoordinates, maximumSpatialCellCoordinates,
                spatialQueryPosition, spatialGrid.minimumBoundary_,
                spatialGridLevel.inverseCellSize_, spatialCellCountsPerAxis,
                masterSearchRadius + spatialGridLevel.maximumSearchRadius_);

            const auto visitSpatialCell = [&](int spatialCellRow)
            {
                const auto spatialCell = spatialGrid.cells_.row(spatialCellRow);
                const int sortedParticleRowEnd = spatialCell.get<GridCell::SortedParticleRowEndField>();
                for (int sortedParticleRow = spatialCell.get<GridCell::SortedParticleRowBeginField>();
                     sortedParticleRow < sortedParticleRowEnd; ++sortedParticleRow)
                {
                    visitCandidate(
                        spatialGrid.sortedParticles_.get<SortedGridParticle::ParticleIndexField>(sortedParticleRow));
                }
            };

            // A large query against a fine sparse spatial grid can span many empty rows of cells.
            if (spatialXScanlineCount > occupiedSpatialCellCount)
            {
                for (int spatialCellRow = spatialGridLevel.cellRowBegin_;
                     spatialCellRow < spatialCellRowEnd; ++spatialCellRow)
                {
                    const std::int64_t spatialCellHash =
                        spatialGrid.cells_.get<GridCell::CellHashField>(spatialCellRow);
                    if (isSpatialCellInSearchBounds(
                        minimumSpatialCellCoordinates, maximumSpatialCellCoordinates,
                        spatialCellCountsPerAxis, spatialCellHash))
                    {
                        visitSpatialCell(spatialCellRow);
                    }
                }
                continue;
            }

            // X scanlines have increasing hashes, so an earlier row cannot match again.
            int spatialCellRow = spatialGridLevel.cellRowBegin_;
            for (int spatialCellZ = minimumSpatialCellCoordinates[2];
                 spatialCellZ <= maximumSpatialCellCoordinates[2] && spatialCellRow < spatialCellRowEnd;
                 ++spatialCellZ)
            {
                for (int spatialCellY = minimumSpatialCellCoordinates[1];
                     spatialCellY <= maximumSpatialCellCoordinates[1] && spatialCellRow < spatialCellRowEnd;
                     ++spatialCellY)
                {
                    const std::int64_t firstSpatialCellHash = spatialGridCellHash(
                        spatialCellCountsPerAxis, minimumSpatialCellCoordinates[0], spatialCellY, spatialCellZ);
                    const std::int64_t lastSpatialCellHash =
                        firstSpatialCellHash + (maximumSpatialCellCoordinates[0] - minimumSpatialCellCoordinates[0]);
                    if (spatialGrid.cells_.get<GridCell::CellHashField>(spatialCellRow) < firstSpatialCellHash)
                    {
                        spatialCellRow = findFirstSpatialCellRowAtOrAboveHash(
                            spatialGrid.cells_, spatialCellRow + 1, spatialCellRowEnd, firstSpatialCellHash);
                    }
                    while (spatialCellRow < spatialCellRowEnd &&
                           spatialGrid.cells_.get<GridCell::CellHashField>(spatialCellRow) <= lastSpatialCellHash)
                    {
                        visitSpatialCell(spatialCellRow++);
                    }
                }
            }
        }
    }

    /// Visits each candidate at its selected slave image.
    /// @tparam t_slaveView Device view containing the original candidate particles.
    /// @tparam t_visitCandidate Callable receiving the slave index, row and image position.
    template <class t_slaveView, class t_visitCandidate>
    __device__ void visitContactCandidates(
        const SpatialGridStorage::SpatialGridView& spatialGrid,
        const t_slaveView& slaveParticles,
        const Vec3& masterPosition,
        const t_visitCandidate& visitCandidate,
        Real masterSearchRadius,
        int firstSpatialGridLevelIndex,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes)
    {
        if (!hasPeriodicAxes(periodicAxes))
        {
            visitSpatialGridCandidates(
                spatialGrid, masterPosition,
                [&](int slaveParticleIndex)
                {
                    const auto slaveParticle = slaveParticles.row(slaveParticleIndex);
                    visitCandidate(
                        slaveParticleIndex, slaveParticle, slaveParticle.template get<PointMass::PositionField>());
                },
                masterSearchRadius, firstSpatialGridLevelIndex);
            return;
        }

        Real maximumSlaveSearchRadius = 0;
        for (int spatialGridLevelIndex = firstSpatialGridLevelIndex;
             spatialGridLevelIndex < spatialGrid.gridLevelCount_; ++spatialGridLevelIndex)
        {
            maximumSlaveSearchRadius =
                detail::max(
                    maximumSlaveSearchRadius, spatialGrid.gridLevels_[spatialGridLevelIndex].maximumSearchRadius_);
        }
        const Vec3& minimumBoundary = spatialGrid.minimumBoundary_;
        const Vec3 foldedMasterPosition =
            wrapPeriodicPosition(masterPosition, minimumBoundary, domainLength, periodicAxes);
        const Real maximumPairSearchRadius = masterSearchRadius + maximumSlaveSearchRadius;
        cuda::std::array<int, 3> minimumSlaveImageIndex{}, maximumSlaveImageIndex{};
        const Real imageRoundoff = computePeriodicQueryImageBounds(
            minimumSlaveImageIndex, maximumSlaveImageIndex,
            foldedMasterPosition, minimumBoundary, domainLength, periodicAxes, maximumPairSearchRadius);
        for (int slaveImageZ = minimumSlaveImageIndex[2]; slaveImageZ <= maximumSlaveImageIndex[2]; ++slaveImageZ)
        {
            for (int slaveImageY = minimumSlaveImageIndex[1]; slaveImageY <= maximumSlaveImageIndex[1]; ++slaveImageY)
            {
                for (int slaveImageX = minimumSlaveImageIndex[0];
                     slaveImageX <= maximumSlaveImageIndex[0]; ++slaveImageX)
                {
                    const FixedArray<int, 3> querySlaveImageIndex{slaveImageX, slaveImageY, slaveImageZ};
                    Real spatialQueryRadius;
                    const Vec3 spatialQueryPosition = computePeriodicSpatialQuery(
                        spatialQueryRadius, foldedMasterPosition, domainLength, querySlaveImageIndex,
                        masterSearchRadius, imageRoundoff);
                    visitSpatialGridCandidates(
                        spatialGrid, spatialQueryPosition,
                        [&](int slaveParticleIndex)
                        {
                            const auto slaveParticle = slaveParticles.row(slaveParticleIndex);
                            cuda::std::array<int, 3> slaveImageIndex{};
                            const Vec3 slaveImagePosition = computePeriodicSlavePosition(
                                slaveImageIndex, masterPosition, foldedMasterPosition,
                                slaveParticle.template get<PointMass::PositionField>(),
                                minimumBoundary, domainLength, periodicAxes);
                            if (slaveImageIndex == querySlaveImageIndex)
                            {
                                visitCandidate(slaveParticleIndex, slaveParticle, slaveImagePosition);
                            }
                        },
                        spatialQueryRadius, firstSpatialGridLevelIndex);
                }
            }
        }
    }

    /// Locates a query in the slave SDF grid and loads its eight corner samples on the device.
    /// @param[out] nearestSdfGridNodeOffset Signed offsets from the nearest SDF nodes in grid spacings.
    /// @param[out] sdfCornerSignedDistances Signed distances in x-fastest corner order [m].
    /// @param queryRadius Broad-phase radius of the sphere or zero for a node query [m].
    /// @param useSphereContactEnvelope True for a sphere query against an infinite-mass slave.
    /// @return True when an SDF cell is found. Both outputs remain unchanged on a miss.
    __device__ inline bool sampleSlaveSdfCell(
        Vec3& nearestSdfGridNodeOffset,
        Real (&sdfCornerSignedDistances)[8],
        const Vec3& queryWorldPosition,
        const Vec3& slavePosition,
        const Quaternion& slaveOrientation,
        const GeometryStorage::DeviceView& geometries,
        int slaveGeometryIndex,
        Real queryRadius,
        bool useSphereContactEnvelope = false)
    {
        const auto slaveGeometry = geometries.geometries_.row(slaveGeometryIndex);
        const auto envelopeAxis = useSphereContactEnvelope
            ? slaveGeometry.get<LevelSetGeometry::VerletEnvelopeAxisField>() : LevelSetVerletEnvelopeAxis::None;
        const auto* envelopeBounds = envelopeAxis != LevelSetVerletEnvelopeAxis::None
            ? &slaveGeometry.get<LevelSetGeometry::SphereContactEnvelopeBoundsField>() : nullptr;
        int sdfCornerNodeIndices[8];
        if (!findSdfContactCell(
            sdfCornerNodeIndices, nearestSdfGridNodeOffset,
            queryWorldPosition,
            slavePosition, slaveOrientation,
            slaveGeometry.get<LevelSetGeometry::GridOriginField>(),
            slaveGeometry.get<LevelSetGeometry::GridNodeCountsPerAxisField>(),
            slaveGeometry.get<LevelSetGeometry::GridSpacingField>(),
            slaveGeometry.get<LevelSetGeometry::InverseGridSpacingField>(),
            queryRadius, slaveGeometry.get<LevelSetGeometry::SearchBoundingRadiusField>(),
            envelopeBounds, envelopeAxis))
        {
            return false;
        }
        const int signedDistanceOffset = slaveGeometry.get<LevelSetGeometry::SignedDistanceOffsetField>();
        for (int sdfCornerIndex = 0; sdfCornerIndex < 8; ++sdfCornerIndex)
        {
            sdfCornerSignedDistances[sdfCornerIndex] =
                geometries.signedDistances_.data_[signedDistanceOffset + sdfCornerNodeIndices[sdfCornerIndex]];
        }
        return true;
    }

    /// Writes a detected sphere-related contact and restores any matching previous spring state.
    /// @param contactRow Assigned row in the active prefix of the current device contact table.
    __device__ inline void writeSphereRelatedContact(
        const ContactHistoryRangeStorage::ConstDeviceView& contactHistoryRanges,
        const SphereRelatedContactHistoryStorage::ConstDeviceView& contactHistories,
        const Vec3& contactPoint,
        const Vec3& contactNormal,
        SphereRelatedContactStorage::DeviceView contacts,
        int contactRow,
        int masterParticleIndex,
        int slaveParticleIndex,
        Real overlap,
        Real effectiveRadius,
        Real effectiveMass,
        bool assembleForcesImmediately)
    {
        using Current = SphereRelatedContact;
        using History = SphereRelatedContactHistory;
        const auto contact = contacts.row(contactRow);
        contact.get<Current::MasterParticleIndexField>() = masterParticleIndex;
        contact.get<Current::SlaveParticleIndexField>() = slaveParticleIndex;
        contact.get<Current::PointField>() = contactPoint;
        contact.get<Current::NormalField>() = contactNormal;
        contact.get<Current::OverlapField>() = overlap;
        contact.get<Current::EffectiveRadiusField>() = effectiveRadius;
        contact.get<Current::EffectiveMassField>() = effectiveMass;
        if (!assembleForcesImmediately)
        {
            contact.get<Current::ForceField>() = Vec3::zero();
            contact.get<Current::TorqueField>() = Vec3::zero();
            contact.get<Current::NormalForceMagnitudeField>() = 0;
            contact.get<Current::NormalElasticEnergyField>() = 0;
            contact.get<Current::SlidingElasticEnergyField>() = 0;
            contact.get<Current::RollingElasticEnergyField>() = 0;
            contact.get<Current::TorsionalElasticEnergyField>() = 0;
        }

        auto& slidingSpringDeformation = contact.get<Current::SlidingSpringDeformationField>();
        auto& rollingSpringDeformation = contact.get<Current::RollingSpringDeformationField>();
        auto& torsionalSpringDeformation = contact.get<Current::TorsionalSpringDeformationField>();
        const int historyBeginOffset = masterParticleIndex == 0 ? 0
            : contactHistoryRanges.data_[masterParticleIndex - 1];
        const int historyEndOffset = contactHistoryRanges.data_[masterParticleIndex];
        int historyRow = historyBeginOffset;
        while (historyRow < historyEndOffset &&
               contactHistories.get<History::SlaveParticleIndexField>(historyRow) != slaveParticleIndex)
        {
            ++historyRow;
        }
        if (historyRow == historyEndOffset)
        {
            slidingSpringDeformation = rollingSpringDeformation = torsionalSpringDeformation = Vec3::zero();
            return;
        }
        const auto history = contactHistories.row(historyRow);
        slidingSpringDeformation = history.get<History::SlidingSpringDeformationField>();
        rollingSpringDeformation = history.get<History::RollingSpringDeformationField>();
        const Real signedTorsionalDeformation = dot(
            history.get<History::TorsionalSpringDeformationField>(), history.get<History::NormalField>());
        torsionalSpringDeformation = signedTorsionalDeformation * contactNormal;
    }

    /// Returns the spatial grid level whose sorted particle interval contains the requested row.
    __device__ inline int findSpatialGridLevelIndexForSortedParticleRow(
        const SpatialGridStorage::SpatialGridView& spatialGrid,
        int sortedParticleRow)
    {
        int spatialGridLevelIndex = 0;
        while (sortedParticleRow >= spatialGrid.gridLevels_[spatialGridLevelIndex].sortedParticleRowEnd_)
        {
            ++spatialGridLevelIndex;
        }
        return spatialGridLevelIndex;
    }

    // Sphere pairs cache only slave indices. Each level-set hit also needs a normal and overlap.
    inline constexpr int k_maxCachedSlavesPerSphere = 8;
    inline constexpr std::size_t k_levelSetHitBytes = 4 * sizeof(Real) + sizeof(int);

    /// Caps the shared hit buffer. Large searches repeat detection when the cache would exceed this budget.
    inline std::size_t contactHitBytes(std::size_t ownerCount, std::size_t bytesPerOwner)
    {
        constexpr std::size_t k_maximumCacheBytes = 64 * 1024 * 1024;
        // Each layout has at least one index per owner.
        return ownerCount <= k_maximumCacheBytes / bytesPerOwner ? ownerCount * bytesPerOwner : 0;
    }

    /// Avoid storing a hit for every surface node when the contact history is sparse.
    inline std::size_t levelSetHitBytes(std::size_t ownerCount, std::size_t historyCapacity, int slotsPerOwner)
    {
        constexpr std::size_t k_maximumOwnersPerContact = 32;
        return slotsPerOwner == 0 || ownerCount > k_maximumOwnersPerContact * historyCapacity
            ? 0 : contactHitBytes(ownerCount, slotsPerOwner * k_levelSetHitBytes);
    }

    /// Prefer two SDF hits for dense mixtures, then one hit if the shared cache budget permits.
    inline int mixedHitSlots(std::size_t sphereCount, std::size_t levelSetCount, std::size_t historyCapacity)
    {
        if (levelSetCount > 1 && historyCapacity * 4 >= sphereCount &&
            levelSetHitBytes(sphereCount, historyCapacity, 2) != 0)
        {
            return 2;
        }
        return levelSetHitBytes(sphereCount, historyCapacity, 1) != 0 ? 1 : 0;
    }

    /// Borrows the shared normal, overlap and slave-index cache for this pass.
    inline Real* levelSetContactHitCache(
        CudaSolverGraph& graph,
        std::size_t ownerCount,
        std::size_t historyCapacity,
        int slotsPerOwner)
    {
        return static_cast<Real*>(graph.contactCache(levelSetHitBytes(ownerCount, historyCapacity, slotsPerOwner)));
    }

    /// Saves one exact SDF hit during the counting pass.
    /// @param slaveParticleIndexOrNeighborRow Mixed contacts store a particle index, node contacts a pair row.
    __device__ inline void saveLevelSetHit(
        const Vec3& contactNormal,
        Real* levelSetHitCache,
        std::size_t cacheSize,
        std::size_t cacheRow,
        Real overlap,
        int slaveParticleIndexOrNeighborRow)
    {
        levelSetHitCache[cacheRow] = contactNormal.x;
        levelSetHitCache[cacheSize + cacheRow] = contactNormal.y;
        levelSetHitCache[2 * cacheSize + cacheRow] = contactNormal.z;
        levelSetHitCache[3 * cacheSize + cacheRow] = overlap;
        reinterpret_cast<int*>(levelSetHitCache + 4 * cacheSize)[cacheRow] = slaveParticleIndexOrNeighborRow;
    }

    /// Loads one cached SDF hit during the fill pass and returns its slave index or pair row.
    /// @param[out] contactNormal Exact world normal computed during counting.
    /// @param[out] overlap Geometric overlap [m].
    __device__ inline int loadLevelSetHit(
        Vec3& contactNormal,
        Real& overlap,
        const Real* levelSetHitCache,
        std::size_t cacheSize,
        std::size_t cacheRow)
    {
        contactNormal = {levelSetHitCache[cacheRow],
                         levelSetHitCache[cacheSize + cacheRow],
                         levelSetHitCache[2 * cacheSize + cacheRow]};
        overlap = levelSetHitCache[3 * cacheSize + cacheRow];
        return reinterpret_cast<const int*>(levelSetHitCache + 4 * cacheSize)[cacheRow];
    }

    /// Invalidates a sphere-based cache when the two largest eligible center motions consume the skin.
    /// @param[in,out] verletNeighbors Sphere-based neighbor table with saved centers.
    /// @param levelSetParticles Mixed-pair targets. Null selects two distinct spheres.
    /// @param stream Orders the device reduction and waits for its two results before returning.
    void launchCheckSphereVerletNeighbors(
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage* levelSetParticles,
        Real particleVerletSkin,
        cudaStream_t stream);

    /// Replays a standalone sphere query, recapturing only after a table has grown.
    /// @param[in,out] interactions Contact ranges and destination rows for the requested pair type.
    /// @param[in,out] verletNeighbors Candidate rows, unused for direct spatial queries.
    /// @param recordSearch Records the same count, scan and fill passes used by the solver.
    /// @param contactTable Sphere or mixed contact table for the capacity check.
    /// @param stream Orders graph execution and the final host count read.
    /// @return Active contact count after the graph completes.
    int launchStandaloneSphereSearch(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        const std::function<void(CudaSolverGraph&, cudaStream_t)>& recordSearch,
        SearchTable contactTable,
        cudaStream_t stream);

    /// Records count, scan and fill in order. The last range end is the active device contact count.
    /// @tparam t_launchContactPass Launches a sphere contact pass with the supplied device views.
    template <class t_launchContactPass>
    void launchCountAndFillSphereContacts(
        CudaSolverGraph& graph,
        SphereRelatedInteractionStorage& interactions,
        const t_launchContactPass& launchContactPass,
        SearchTable table,
        cudaStream_t stream)
    {
        auto& ranges = interactions.contactRanges();
        const auto contactRanges = ranges.device();
        if (contactRanges.size_ == 0)
        {
            return;
        }
        const auto historyRanges = interactions.contactHistoryRanges().readOnlyDevice();
        const auto histories = interactions.contactHistories().readOnlyDevice();
        // Empty output selects the count pass. A full table with zero capacity must grow before filling.
        launchContactPass(contactRanges, SphereRelatedContactStorage::DeviceView{}, historyRanges, histories);
        const auto contactCapacity = interactions.contacts().deviceRowCount();
        graph.launchScan(ranges, table, contactCapacity, stream);
        if (contactCapacity > 0)
        {
            launchContactPass(contactRanges, interactions.contacts().device(), historyRanges, histories);
        }
    }
} // namespace fundem
