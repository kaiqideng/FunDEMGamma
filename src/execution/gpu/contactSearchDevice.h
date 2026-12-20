/// @file contactSearchDevice.h
#pragma once

#include "contactSearchKernel.h"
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
#include <memory>

namespace fundem::gpuSearch
{
    inline constexpr int k_threadsPerBlock = 128;

    /// Returns the number of CUDA blocks required for a nonempty row count.
    inline int computeBlockCount(int rowCount)
    {
        return 1 + (rowCount - 1) / k_threadsPerBlock;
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
            if (spatialXScanlineCount > spatialGridLevel.cellRowEnd_ - spatialGridLevel.cellRowBegin_)
            {
                for (int spatialCellRow = spatialGridLevel.cellRowBegin_;
                     spatialCellRow < spatialGridLevel.cellRowEnd_; ++spatialCellRow)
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

            for (int spatialCellZ = minimumSpatialCellCoordinates[2];
                 spatialCellZ <= maximumSpatialCellCoordinates[2]; ++spatialCellZ)
            {
                for (int spatialCellY = minimumSpatialCellCoordinates[1];
                     spatialCellY <= maximumSpatialCellCoordinates[1]; ++spatialCellY)
                {
                    const std::int64_t firstSpatialCellHash = spatialGridCellHash(
                        spatialCellCountsPerAxis, minimumSpatialCellCoordinates[0], spatialCellY, spatialCellZ);
                    const std::int64_t lastSpatialCellHash =
                        firstSpatialCellHash + (maximumSpatialCellCoordinates[0] - minimumSpatialCellCoordinates[0]);
                    int spatialCellRow = findFirstSpatialCellRowAtOrAboveHash(
                        spatialGrid.cells_, spatialGridLevel.cellRowBegin_, spatialGridLevel.cellRowEnd_,
                        firstSpatialCellHash);
                    while (spatialCellRow < spatialGridLevel.cellRowEnd_ &&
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
        for (int z = minimumSlaveImageIndex[2]; z <= maximumSlaveImageIndex[2]; ++z)
        {
            for (int y = minimumSlaveImageIndex[1]; y <= maximumSlaveImageIndex[1]; ++y)
            {
                for (int x = minimumSlaveImageIndex[0]; x <= maximumSlaveImageIndex[0]; ++x)
                {
                    const cuda::std::array<int, 3> querySlaveImageIndex{x, y, z};
                    const Vec3 spatialQueryPosition = computePeriodicSpatialQueryPosition(
                        foldedMasterPosition, domainLength, querySlaveImageIndex);
                    const Real spatialQueryRadius =
                        x == 0 && y == 0 && z == 0 ? masterSearchRadius : masterSearchRadius + imageRoundoff;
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
        slidingSpringDeformation = rollingSpringDeformation = torsionalSpringDeformation = Vec3::zero();
        const int historyBeginOffset = masterParticleIndex == 0 ? 0
            : contactHistoryRanges.data_[masterParticleIndex - 1];
        const int historyEndOffset = contactHistoryRanges.data_[masterParticleIndex];
        for (int historyRow = historyBeginOffset; historyRow < historyEndOffset; ++historyRow)
        {
            const auto history = contactHistories.row(historyRow);
            if (history.get<History::SlaveParticleIndexField>() == slaveParticleIndex)
            {
                slidingSpringDeformation = history.get<History::SlidingSpringDeformationField>();
                rollingSpringDeformation = history.get<History::RollingSpringDeformationField>();
                const Real signedTorsionalDeformation = dot(
                    history.get<History::TorsionalSpringDeformationField>(), history.get<History::NormalField>());
                torsionalSpringDeformation = signedTorsionalDeformation * contactNormal;
                break;
            }
        }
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

    /// Allocates scratch space whose release is ordered after use on the supplied stream.
    inline auto allocateVerletSearchBufferDevice(std::size_t scratchBytes, cudaStream_t stream)
    {
        void* scratchBuffer{};
        throwOnCudaError(cudaMallocAsync(&scratchBuffer, scratchBytes, stream));
        const auto release = [stream](void* pointer)
        {
            cudaFreeAsync(pointer, stream);
        };
        return std::unique_ptr<void, decltype(release)>(scratchBuffer, release);
    }

    /// Allocates optional first-contact storage, released on stream after both passes.
    /// The 64 MiB per-batch limit bounds scratch space. Require at least one recent hit per warp on average.
    /// Four planes store normal components and overlap. A final int plane identifies a slave or pair row.
    /// Skip a cold or sparse batch and fall back to the regular two passes under memory pressure.
    inline auto allocateFirstContactBuffer(
        std::size_t ownerCount,
        std::size_t previousContactCount,
        cudaStream_t stream)
    {
        constexpr std::size_t k_bytesPerOwner = 4 * sizeof(Real) + sizeof(int);
        constexpr std::size_t k_maximumScratchBytes = 64 * 1024 * 1024;
        constexpr std::size_t k_maximumOwnersPerContact = 32;
        void* allocation = nullptr;
        if (ownerCount != 0 && ownerCount <= k_maximumScratchBytes / k_bytesPerOwner &&
            ownerCount <= k_maximumOwnersPerContact * previousContactCount)
        {
            const auto status = cudaMallocAsync(&allocation, ownerCount * k_bytesPerOwner, stream);
            if (status == cudaErrorMemoryAllocation)
            {
                const auto lastError = cudaGetLastError();
                if (lastError != cudaErrorMemoryAllocation)
                {
                    throwOnCudaError(lastError);
                }
                allocation = nullptr;
            }
            else
            {
                throwOnCudaError(status);
            }
        }
        const auto release = [stream](Real* pointer)
        {
            cudaFreeAsync(pointer, stream);
        };
        return std::unique_ptr<Real, decltype(release)>(static_cast<Real*>(allocation), release);
    }

    /// Saves the exact first hit of an owner during the counting pass.
    /// @param slaveParticleIndexOrNeighborRow Mixed contacts store a particle index, node contacts a pair row.
    __device__ inline void saveFirstContact(
        const Vec3& contactNormal,
        Real* firstContactBuffer,
        std::size_t ownerCount,
        std::size_t ownerIndex,
        Real overlap,
        int slaveParticleIndexOrNeighborRow)
    {
        firstContactBuffer[ownerIndex] = contactNormal.x;
        firstContactBuffer[ownerCount + ownerIndex] = contactNormal.y;
        firstContactBuffer[2 * ownerCount + ownerIndex] = contactNormal.z;
        firstContactBuffer[3 * ownerCount + ownerIndex] = overlap;
        reinterpret_cast<int*>(firstContactBuffer + 4 * ownerCount)[ownerIndex] = slaveParticleIndexOrNeighborRow;
    }

    /// Loads the only hit of an owner during the fill pass and returns its slave index or pair row.
    /// @param[out] contactNormal Exact world normal computed during counting.
    /// @param[out] overlap Geometric overlap [m].
    __device__ inline int loadFirstContact(
        Vec3& contactNormal,
        Real& overlap,
        const Real* firstContactBuffer,
        std::size_t ownerCount,
        std::size_t ownerIndex)
    {
        contactNormal = {firstContactBuffer[ownerIndex],
                         firstContactBuffer[ownerCount + ownerIndex],
                         firstContactBuffer[2 * ownerCount + ownerIndex]};
        overlap = firstContactBuffer[3 * ownerCount + ownerIndex];
        return reinterpret_cast<const int*>(firstContactBuffer + 4 * ownerCount)[ownerIndex];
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

    // Each launcher lends its callback by reference for the host-side passes.
    using SphereContactPass = std::function<void(
        const NeighborRangeStorage::DeviceView&,
        const SphereRelatedContactStorage::DeviceView&,
        const ContactHistoryRangeStorage::ConstDeviceView&,
        const SphereRelatedContactHistoryStorage::ConstDeviceView&,
        bool writeContactRows)>;

    /// Runs sphere contact counting, determines the active count, then enqueues a fill.
    /// @param[in,out] interactions Device ranges and current contact table for the batch.
    /// @param launchContactPass Callback that enqueues the chosen count or fill kernel.
    /// @param stream Stream ordering count, scan, capacity growth and fill.
    /// @return Active contact count on the host. The fill may still be running on stream.
    int launchCountAndFillSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereContactPass& launchContactPass,
        cudaStream_t stream);
} // namespace fundem::gpuSearch
