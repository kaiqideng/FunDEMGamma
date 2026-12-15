/// @file contactSearchKernel.cu
#include "contactSearchKernel.h"

#include "data/CudaStatus.h"
#include "execution/gpu/updateParticleGridCellMappingKernel.h"
#include "execution/sharedCore/contactDetection.h"
#include "execution/sharedCore/levelSetParticleVerlet.h"
#include "execution/sharedCore/periodicBoundary.h"
#include "execution/sharedCore/periodicGridSearch.h"
#include "interaction/storage/SphereSphereVerletStorage.h"
#include "math/Indexing.h"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cuda_runtime.h>
#include <thrust/iterator/counting_iterator.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>

namespace fundem
{
    namespace
    {
        constexpr int k_threadsPerBlock = 128;
        using SphereSphereSlaveIndexStorage = HostDeviceStorage<SphereSphereVerletStorage::SlaveSphereIndex>;
        using SphereSphereSlaveIndexField = SphereSphereVerletStorage::SlaveSphereIndex::ValueField;
        using SphereSphereReferencePositionField = SphereSphereVerletStorage::ReferencePosition::ValueField;

        /// Returns the number of CUDA blocks required for a nonempty row count.
        int computeBlockCount(int rowCount)
        {
            return 1 + (rowCount - 1) / k_threadsPerBlock;
        }

        /// Finds the first sparse cell at or above a hash, or the exclusive end of the supplied range.
        __device__ int findFirstCellRowAtOrAboveHash(
            const GridCellStorage::ConstDeviceView& cells,
            int firstCellRow,
            int cellEndOffset,
            std::int64_t targetCellHash)
        {
            while (firstCellRow < cellEndOffset)
            {
                const int middleCellRow = firstCellRow + (cellEndOffset - firstCellRow) / 2;
                if (cells.get<GridCell::CellHashField>(middleCellRow) < targetCellHash)
                {
                    firstCellRow = middleCellRow + 1;
                }
                else
                {
                    cellEndOffset = middleCellRow;
                }
            }
            return firstCellRow;
        }

        /// Traverses the occupied cells intersecting a query and visits their original particle indices.
        /// @tparam t_visitCandidate Device callable accepting one original particle index.
        template <class t_visitCandidate>
        __device__ void visitGridCandidates(
            const SpatialGridStorage::SpatialGridView& grid,
            const Vec3& queryPosition,
            const t_visitCandidate& visitCandidate,
            Real searchRadius,
            int firstGridLevelIndex)
        {
            for (int gridLevelIndex = firstGridLevelIndex; gridLevelIndex < grid.gridLevelCount; ++gridLevelIndex)
            {
                const auto& gridLevel = grid.gridLevels[gridLevelIndex];
                if (gridLevel.sortedParticleRowBegin == gridLevel.sortedParticleRowEnd)
                {
                    continue;
                }
                const auto& cellCountsPerAxis = gridLevel.cellCountsPerAxis;
                int minimumCellCoordinates[3], maximumCellCoordinates[3];
                const auto searchCellRowCount = computeGridSearchBounds(
                    minimumCellCoordinates, maximumCellCoordinates,
                    queryPosition, grid.minimumBoundary,
                    gridLevel.inverseCellSize, cellCountsPerAxis,
                    searchRadius + gridLevel.maximumSearchRadius);

                const auto visitCell = [&](int cellRow)
                {
                    const auto cell = grid.cells.row(cellRow);
                    const int sortedParticleEndOffset = cell.get<GridCell::SortedParticleRowEndField>();
                    for (int sortedParticleRow = cell.get<GridCell::SortedParticleRowBeginField>();
                         sortedParticleRow < sortedParticleEndOffset; ++sortedParticleRow)
                    {
                        visitCandidate(
                            grid.sortedParticles.get<SortedGridParticle::ParticleIndexField>(sortedParticleRow));
                    }
                };

                // A large query against a fine sparse grid can span many empty rows of cells.
                if (searchCellRowCount > gridLevel.cellRowEnd - gridLevel.cellRowBegin)
                {
                    for (int cellRow = gridLevel.cellRowBegin; cellRow < gridLevel.cellRowEnd; ++cellRow)
                    {
                        const std::int64_t cellHash = grid.cells.get<GridCell::CellHashField>(cellRow);
                        if (isGridCellInSearchBounds(
                            minimumCellCoordinates, maximumCellCoordinates,
                            cellCountsPerAxis, cellHash))
                        {
                            visitCell(cellRow);
                        }
                    }
                    continue;
                }

                for (int cellZ = minimumCellCoordinates[2]; cellZ <= maximumCellCoordinates[2]; ++cellZ)
                {
                    for (int cellY = minimumCellCoordinates[1]; cellY <= maximumCellCoordinates[1]; ++cellY)
                    {
                        const std::int64_t firstCellHash = spatialGridCellHash(
                            cellCountsPerAxis, minimumCellCoordinates[0], cellY, cellZ);
                        const std::int64_t lastCellHash =
                            firstCellHash + (maximumCellCoordinates[0] - minimumCellCoordinates[0]);
                        int cellRow = findFirstCellRowAtOrAboveHash(
                            grid.cells, gridLevel.cellRowBegin, gridLevel.cellRowEnd, firstCellHash);
                        while (cellRow < gridLevel.cellRowEnd &&
                               grid.cells.get<GridCell::CellHashField>(cellRow) <= lastCellHash)
                        {
                            visitCell(cellRow++);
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
            const SpatialGridStorage::SpatialGridView& grid,
            const t_slaveView& slaveParticles,
            const Vec3& masterPosition,
            const t_visitCandidate& visitCandidate,
            Real searchRadius,
            int firstGridLevelIndex,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes)
        {
            if (!hasPeriodicAxes(periodicAxes))
            {
                visitGridCandidates(
                    grid, masterPosition,
                    [&](int slaveParticleIndex)
                    {
                        const auto slave = slaveParticles.row(slaveParticleIndex);
                        visitCandidate(slaveParticleIndex, slave, slave.template get<PointMass::PositionField>());
                    },
                    searchRadius, firstGridLevelIndex);
                return;
            }

            Real maximumSearchRadius = 0;
            for (int gridLevelIndex = firstGridLevelIndex; gridLevelIndex < grid.gridLevelCount; ++gridLevelIndex)
            {
                maximumSearchRadius =
                    detail::max(maximumSearchRadius, grid.gridLevels[gridLevelIndex].maximumSearchRadius);
            }
            const Vec3& minimumBoundary = grid.minimumBoundary;
            const Vec3 foldedMasterPosition =
                wrapPeriodicPosition(masterPosition, minimumBoundary, domainLength, periodicAxes);
            const Real reach = searchRadius + maximumSearchRadius;
            cuda::std::array<int, 3> minimumSlaveImageIndex{}, maximumSlaveImageIndex{};
            computePeriodicQueryImageBounds(
                minimumSlaveImageIndex, maximumSlaveImageIndex,
                foldedMasterPosition, minimumBoundary, domainLength, periodicAxes, reach);
            const Real imageRoundoff = periodicQueryRoundoff(minimumBoundary, domainLength, periodicAxes, reach);
            for (int z = minimumSlaveImageIndex[2]; z <= maximumSlaveImageIndex[2]; ++z)
            {
                for (int y = minimumSlaveImageIndex[1]; y <= maximumSlaveImageIndex[1]; ++y)
                {
                    for (int x = minimumSlaveImageIndex[0]; x <= maximumSlaveImageIndex[0]; ++x)
                    {
                        const cuda::std::array<int, 3> querySlaveImageIndex{x, y, z};
                        Vec3 queryPosition = foldedMasterPosition;
                        for (int axis = 0; axis < 3; ++axis)
                        {
                            if (querySlaveImageIndex[axis] != 0)
                            {
                                queryPosition[axis] -= querySlaveImageIndex[axis] * domainLength[axis];
                            }
                        }
                        const Real queryRadius =
                            x == 0 && y == 0 && z == 0 ? searchRadius : searchRadius + imageRoundoff;
                        visitGridCandidates(
                            grid, queryPosition,
                            [&](int slaveParticleIndex)
                            {
                                const auto slave = slaveParticles.row(slaveParticleIndex);
                                cuda::std::array<int, 3> slaveImageIndex{};
                                const Vec3 slaveImagePosition = computePeriodicSlavePosition(
                                    slaveImageIndex, masterPosition, slave.template get<PointMass::PositionField>(),
                                    minimumBoundary, domainLength, periodicAxes);
                                if (slaveImageIndex == querySlaveImageIndex)
                                {
                                    visitCandidate(slaveParticleIndex, slave, slaveImagePosition);
                                }
                            },
                            queryRadius, firstGridLevelIndex);
                    }
                }
            }
        }

        /// Locates a query in the slave field and loads its eight corner samples on the device.
        /// @param[out] cellFraction Fractional coordinates in the selected cell.
        /// @param[out] cornerSignedDistances Signed distances in x-fastest corner order [m].
        /// @param queryRadius Broad-phase radius of the sphere or zero for a node query [m].
        /// @param useSphereContactEnvelope True for a sphere query against an infinite-mass slave.
        /// @return True when a cell is found. Both outputs remain unchanged on a miss.
        __device__ bool sampleSlaveLevelSetCell(
            Vec3& cellFraction,
            Real (&cornerSignedDistances)[8],
            const Vec3& queryWorldPosition,
            const Vec3& slavePosition,
            const Quaternion& slaveOrientation,
            const GeometryStorage::DeviceView& geometries,
            int slaveGeometryIndex,
            Real queryRadius,
            bool useSphereContactEnvelope = false)
        {
            const auto slaveGeometry = geometries.geometries.row(slaveGeometryIndex);
            const auto envelopeAxis = useSphereContactEnvelope
                ? slaveGeometry.get<LevelSetGeometry::VerletEnvelopeAxisField>() : LevelSetVerletEnvelopeAxis::None;
            const auto* envelopeBounds = envelopeAxis != LevelSetVerletEnvelopeAxis::None
                ? &slaveGeometry.get<LevelSetGeometry::SphereContactEnvelopeBoundsField>() : nullptr;
            int cornerNodeIndices[8];
            if (!findLevelSetContactCell(
                cornerNodeIndices, cellFraction,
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
            for (int cornerIndex = 0; cornerIndex < 8; ++cornerIndex)
            {
                cornerSignedDistances[cornerIndex] = geometries.signedDistances.get<SignedDistance::ValueField>(
                    signedDistanceOffset + cornerNodeIndices[cornerIndex]);
            }
            return true;
        }

        /// Writes a detected sphere-related contact and restores any matching previous spring state.
        /// @param contactRow Assigned row in the active prefix of the current device contact table.
        __device__ void writeSphereRelatedContact(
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
            Real effectiveMass)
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
            contact.get<Current::ForceField>() = Vec3::zero();
            contact.get<Current::TorqueField>() = Vec3::zero();
            contact.get<Current::NormalForceMagnitudeField>() = 0;
            contact.get<Current::NormalElasticEnergyField>() = 0;
            contact.get<Current::SlidingElasticEnergyField>() = 0;
            contact.get<Current::RollingElasticEnergyField>() = 0;
            contact.get<Current::TorsionalElasticEnergyField>() = 0;

            auto& slidingSpringDeformation = contact.get<Current::SlidingSpringDeformationField>();
            auto& rollingSpringDeformation = contact.get<Current::RollingSpringDeformationField>();
            auto& torsionalSpringDeformation = contact.get<Current::TorsionalSpringDeformationField>();
            slidingSpringDeformation = rollingSpringDeformation = torsionalSpringDeformation = Vec3::zero();
            const int historyBeginOffset = masterParticleIndex == 0 ? 0
                : contactHistoryRanges.get<ContactHistoryRange::EndOffsetField>(masterParticleIndex - 1);
            const int historyEndOffset =
                contactHistoryRanges.get<ContactHistoryRange::EndOffsetField>(masterParticleIndex);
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

        /// Returns the grid level whose sorted particle interval contains the requested row.
        __device__ int findParticleSearchGridLevel(
            const SpatialGridStorage::SpatialGridView& grid,
            int sortedParticleRow)
        {
            int gridLevelIndex = 0;
            while (sortedParticleRow >= grid.gridLevels[gridLevelIndex].sortedParticleRowEnd)
            {
                ++gridLevelIndex;
            }
            return gridLevelIndex;
        }

        /// Counts or writes one owner's sphere contacts from current grid cells or buffered candidates.
        /// @tparam t_writeContactRows True to fill previously scanned owner ranges.
        template <bool t_writeContactRows>
        __global__ void searchSphereSphereContactsKernel(
            NeighborRangeStorage::DeviceView contactRanges,
            SphereRelatedContactStorage::DeviceView contacts,
            ContactHistoryRangeStorage::ConstDeviceView contactHistoryRanges,
            SphereRelatedContactHistoryStorage::ConstDeviceView contactHistories,
            NeighborRangeStorage::ConstDeviceView neighborRanges,
            SphereSphereSlaveIndexStorage::ConstDeviceView slaveSphereIndices,
            SphereStorage::ConstDeviceView spheres,
            SpatialGridStorage::SpatialGridView sphereGrid,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes)
        {
            const int sortedParticleRow = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (sortedParticleRow >= static_cast<int>(spheres.size))
            {
                return;
            }
            const int masterParticleIndex =
                sphereGrid.sortedParticles.get<SortedGridParticle::ParticleIndexField>(sortedParticleRow);
            int nextContactRow = 0;
            if constexpr (t_writeContactRows)
            {
                const int ownerContactCount = contactRanges.get<NeighborRange::CountField>(masterParticleIndex);
                if (ownerContactCount == 0)
                {
                    return;
                }
                nextContactRow =
                    contactRanges.get<NeighborRange::EndOffsetField>(masterParticleIndex) - ownerContactCount;
            }
            const auto masterSphere = spheres.row(masterParticleIndex);
            const Real masterInverseMass = masterSphere.get<PointMass::InverseMassField>();
            if (masterInverseMass == 0)
            {
                if constexpr (!t_writeContactRows)
                {
                    contactRanges.get<NeighborRange::CountField>(masterParticleIndex) = 0;
                }
                return;
            }
            const Vec3 masterPosition = masterSphere.get<PointMass::PositionField>();
            const Real masterRadius = masterSphere.get<Sphere::RadiusField>();
            const auto visitSpherePair = [&](
                const auto& slaveSphere,
                const Vec3& slavePosition,
                int slaveParticleIndex,
                Real slaveRadius)
            {
                if constexpr (t_writeContactRows)
                {
                    Vec3 contactPoint, contactNormal;
                    Real overlap, effectiveRadius;
                    if (detectSphereSphereContact(
                        contactPoint, contactNormal, overlap, effectiveRadius,
                        masterPosition, slavePosition,
                        masterRadius, slaveRadius))
                    {
                        const Real slaveInverseMass = slaveSphere.template get<PointMass::InverseMassField>();
                        writeSphereRelatedContact(
                            contactHistoryRanges, contactHistories,
                            contactPoint, contactNormal,
                            contacts, nextContactRow,
                            masterParticleIndex, slaveParticleIndex,
                            overlap, effectiveRadius, computeEffectiveMass(masterInverseMass, slaveInverseMass));
                        ++nextContactRow;
                    }
                }
                else
                {
                    const Real radiusSum = masterRadius + slaveRadius;
                    nextContactRow += hasSphereSphereContact(
                        distanceSquared(masterPosition, slavePosition), radiusSum * radiusSum);
                }
            };
            if (neighborRanges.size == 0)
            {
                const int masterGridLevelIndex = findParticleSearchGridLevel(sphereGrid, sortedParticleRow);
                visitContactCandidates(
                    sphereGrid, spheres, masterPosition,
                    [&](int slaveParticleIndex, const auto& slaveSphere, const Vec3& slavePosition)
                    {
                        const Real slaveRadius = slaveSphere.template get<Sphere::RadiusField>();
                        if (isContactPairOwner(
                                masterParticleIndex, slaveParticleIndex, masterRadius, slaveRadius,
                                slaveSphere.template get<PointMass::InverseMassField>()))
                        {
                            visitSpherePair(slaveSphere, slavePosition, slaveParticleIndex, slaveRadius);
                        }
                    },
                    masterRadius, masterGridLevelIndex, domainLength, periodicAxes);
            }
            else
            {
                const auto neighborRange = neighborRanges.row(masterParticleIndex);
                const int endOffset = neighborRange.get<NeighborRange::EndOffsetField>();
                const int beginOffset = endOffset - neighborRange.get<NeighborRange::CountField>();
                const bool isPeriodic = hasPeriodicAxes(periodicAxes);
                for (int neighborRow = beginOffset; neighborRow < endOffset; ++neighborRow)
                {
                    const int slaveParticleIndex = slaveSphereIndices.get<SphereSphereSlaveIndexField>(neighborRow);
                    const auto slaveSphere = spheres.row(slaveParticleIndex);
                    Vec3 slavePosition = slaveSphere.get<PointMass::PositionField>();
                    if (isPeriodic)
                    {
                        cuda::std::array<int, 3> slaveImageIndex{};
                        slavePosition = computePeriodicSlavePosition(
                            slaveImageIndex, masterPosition, slavePosition,
                            sphereGrid.minimumBoundary, domainLength, periodicAxes);
                    }
                    const Real slaveRadius = slaveSphere.get<Sphere::RadiusField>();
                    visitSpherePair(slaveSphere, slavePosition, slaveParticleIndex, slaveRadius);
                }
            }
            if constexpr (!t_writeContactRows)
            {
                contactRanges.get<NeighborRange::CountField>(masterParticleIndex) = nextContactRow;
            }
        }

        /// Counts or writes a sphere master's contacts with candidate level-set fields.
        /// @param writeContactRows False for counting, true for filling previously scanned owner ranges.
        __global__ void searchSphereLevelSetContactsKernel(
            NeighborRangeStorage::DeviceView contactRanges,
            SphereRelatedContactStorage::DeviceView contacts,
            ContactHistoryRangeStorage::ConstDeviceView contactHistoryRanges,
            SphereRelatedContactHistoryStorage::ConstDeviceView contactHistories,
            SphereStorage::ConstDeviceView spheres,
            LevelSetParticleStorage::ConstDeviceView levelSetParticles,
            GeometryStorage::DeviceView geometries,
            SpatialGridStorage::SpatialGridView levelSetGrid,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            bool writeContactRows)
        {
            const int masterParticleIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (masterParticleIndex >= static_cast<int>(spheres.size))
            {
                return;
            }
            int nextContactRow = 0;
            if (writeContactRows)
            {
                const int ownerContactCount = contactRanges.get<NeighborRange::CountField>(masterParticleIndex);
                if (ownerContactCount == 0)
                {
                    return;
                }
                nextContactRow =
                    contactRanges.get<NeighborRange::EndOffsetField>(masterParticleIndex) - ownerContactCount;
            }
            const auto masterSphere = spheres.row(masterParticleIndex);
            const Vec3 masterPosition = masterSphere.get<PointMass::PositionField>();
            const Real masterRadius = masterSphere.get<Sphere::RadiusField>();
            const Real masterInverseMass = masterSphere.get<PointMass::InverseMassField>();
            visitContactCandidates(
                levelSetGrid, levelSetParticles, masterPosition,
                [&](int slaveParticleIndex, const auto& slaveParticle, const Vec3& slavePosition)
                {
                    const Real slaveInverseMass = slaveParticle.template get<PointMass::InverseMassField>();
                    if (masterInverseMass == 0 && slaveInverseMass == 0)
                    {
                        return;
                    }
                    const int slaveGeometryIndex =
                        slaveParticle.template get<LevelSetParticle::GeometryIndexField>();
                    const auto slaveGeometry = geometries.geometries.row(slaveGeometryIndex);
                    const Quaternion slaveOrientation = slaveParticle.template get<RigidBody::OrientationField>();
                    Vec3 cellFraction;
                    Real cornerSignedDistances[8];
                    if (!sampleSlaveLevelSetCell(
                        cellFraction, cornerSignedDistances,
                        masterPosition,
                        slavePosition, slaveOrientation,
                        geometries, slaveGeometryIndex,
                        masterRadius, slaveInverseMass == 0))
                    {
                        return;
                    }
                    const Real inverseGridSpacing = slaveGeometry.get<LevelSetGeometry::InverseGridSpacingField>();
                    Vec3 contactPoint, contactNormal;
                    Real overlap;
                    if (detectSphereLevelSetContact(
                        contactPoint, contactNormal, overlap,
                        masterPosition, slaveOrientation,
                        cellFraction, cornerSignedDistances,
                        inverseGridSpacing, masterRadius))
                    {
                        if (writeContactRows)
                        {
                            writeSphereRelatedContact(
                                contactHistoryRanges, contactHistories,
                                contactPoint, contactNormal,
                                contacts, nextContactRow,
                                masterParticleIndex, slaveParticleIndex,
                                overlap, masterRadius,
                                computeEffectiveMass(masterInverseMass, slaveInverseMass));
                        }
                        ++nextContactRow;
                    }
                },
                masterRadius, 0, domainLength, periodicAxes);
            if (!writeContactRows)
            {
                contactRanges.get<NeighborRange::CountField>(masterParticleIndex) = nextContactRow;
            }
        }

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
            cudaStream_t stream)
        {
            auto& contactRangeStorage = interactions.contactRanges();
            const auto contactRanges = contactRangeStorage.device();
            const auto contactHistoryRanges = interactions.contactHistoryRanges().readOnlyDevice();
            if (contactRanges.size == 0)
            {
                return interactions.downloadContactCount(stream);
            }
            // On the first step each owner has an empty history range and there are no saved history rows.
            interactions.contactHistories().ensureRowsDevice(0, stream);
            const auto contactHistories = interactions.contactHistories().readOnlyDevice();
            launchContactPass(
                contactRanges, SphereRelatedContactStorage::DeviceView{},
                contactHistoryRanges, contactHistories,
                false);
            NeighborRange::launchComputePrefixSumOnDevice(contactRangeStorage, stream);
            const int totalContactCount = interactions.downloadContactCount(stream);
            if (totalContactCount > 0)
            {
                launchContactPass(
                    contactRanges, interactions.contacts().device(),
                    contactHistoryRanges, contactHistories,
                    true);
            }
            return totalContactCount;
        }

        /// Counts and fills current sphere contacts using the selected candidate source.
        int launchDetectSphereSphereContacts(
            SphereRelatedInteractionStorage& interactions,
            const SphereStorage::ConstDeviceView& spheres,
            const SpatialGridStorage::SpatialGridView& sphereGrid,
            const NeighborRangeStorage::ConstDeviceView& neighborRanges,
            const SphereSphereSlaveIndexStorage::ConstDeviceView& slaveSphereIndices,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            cudaStream_t stream)
        {
            const auto launchContactPass = [&](
                const NeighborRangeStorage::DeviceView& contactRanges,
                const SphereRelatedContactStorage::DeviceView& contacts,
                const ContactHistoryRangeStorage::ConstDeviceView& contactHistoryRanges,
                const SphereRelatedContactHistoryStorage::ConstDeviceView& contactHistories,
                bool writeContactRows)
            {
                const auto searchKernel = writeContactRows
                    ? searchSphereSphereContactsKernel<true> : searchSphereSphereContactsKernel<false>;
                const int sphereBlockCount = computeBlockCount(static_cast<int>(spheres.size));
                searchKernel<<<sphereBlockCount, k_threadsPerBlock, 0, stream>>>(
                    contactRanges, contacts, contactHistoryRanges, contactHistories,
                    neighborRanges, slaveSphereIndices, spheres, sphereGrid, domainLength, periodicAxes);
                throwOnCudaError(cudaGetLastError());
            };
            return launchCountAndFillSphereContacts(interactions, std::cref(launchContactPass), stream);
        }
    } // namespace

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereGrid,
        cudaStream_t stream)
    {
        return launchSearchSphereSphereContacts(
            interactions, spheres, sphereGrid, {}, {}, stream);
    }

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream)
    {
        return launchDetectSphereSphereContacts(
            interactions, spheres.readOnlyDevice(), sphereGrid.readOnlyDevice(),
            NeighborRangeStorage::ConstDeviceView{NeighborRangeStorage::DeviceView{}},
            SphereSphereSlaveIndexStorage::ConstDeviceView{SphereSphereSlaveIndexStorage::DeviceView{}},
            domainLength, periodicAxes, stream);
    }

    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        cudaStream_t stream)
    {
        return launchSearchSphereLevelSetContacts(
            interactions, spheres, levelSetParticles, geometries, levelSetGrid, {}, {}, stream);
    }

    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream)
    {
        const auto sphereView = spheres.readOnlyDevice();
        const auto levelSetParticleView = levelSetParticles.readOnlyDevice();
        const auto geometryView = geometries.device();
        const auto levelSetGridView = levelSetGrid.readOnlyDevice();
        const auto launchContactPass = [&](
            const NeighborRangeStorage::DeviceView& contactRanges,
            const SphereRelatedContactStorage::DeviceView& contacts,
            const ContactHistoryRangeStorage::ConstDeviceView& contactHistoryRanges,
            const SphereRelatedContactHistoryStorage::ConstDeviceView& contactHistories,
            bool writeContactRows)
        {
            const int sphereBlockCount = computeBlockCount(static_cast<int>(sphereView.size));
            searchSphereLevelSetContactsKernel<<<sphereBlockCount, k_threadsPerBlock, 0, stream>>>(
                contactRanges, contacts,
                contactHistoryRanges, contactHistories,
                sphereView, levelSetParticleView,
                geometryView, levelSetGridView,
                domainLength, periodicAxes, writeContactRows);
        };
        return launchCountAndFillSphereContacts(interactions, std::cref(launchContactPass), stream);
    }

    namespace
    {
        /// Counts or writes the broad-phase slave candidates for each level-set master.
        /// @param writeNeighborRows True to fill scanned ranges and initialize both candidate area sums.
        __global__ void findLevelSetParticleNeighborsKernel(
            NeighborRangeStorage::DeviceView particleNeighborRanges,
            LevelSetParticleNeighborStorage::DeviceView particleNeighbors,
            LevelSetParticleStorage::ConstDeviceView levelSetParticles,
            GeometryStorage::DeviceView geometries,
            SpatialGridStorage::SpatialGridView levelSetGrid,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            Real particleSkin,
            bool writeNeighborRows)
        {
            const int sortedParticleRow = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (sortedParticleRow >= static_cast<int>(levelSetParticles.size))
            {
                return;
            }
            const int masterParticleIndex =
                levelSetGrid.sortedParticles.get<SortedGridParticle::ParticleIndexField>(sortedParticleRow);
            const auto masterParticle = levelSetParticles.row(masterParticleIndex);
            const auto masterNeighborRange = particleNeighborRanges.row(masterParticleIndex);
            if (masterParticle.get<PointMass::InverseMassField>() == 0)
            {
                if (!writeNeighborRows)
                {
                    masterNeighborRange.get<NeighborRange::CountField>() = 0;
                }
                return;
            }

            const Vec3 masterPosition = masterParticle.get<PointMass::PositionField>();
            const Real masterBoundingRadius = geometries.geometries.get<LevelSetGeometry::BoundingRadiusField>(
                masterParticle.get<LevelSetParticle::GeometryIndexField>());
            const Real bufferedMasterRadius = masterBoundingRadius + particleSkin;
            int masterNeighborCount = 0;
            const int firstNeighborRow = writeNeighborRows
                ? masterNeighborRange.get<NeighborRange::EndOffsetField>()
                    - masterNeighborRange.get<NeighborRange::CountField>()
                : 0;
            const int masterGridLevelIndex = findParticleSearchGridLevel(levelSetGrid, sortedParticleRow);
            visitContactCandidates(
                levelSetGrid, levelSetParticles, masterPosition,
                [&](int slaveParticleIndex, const auto& slaveParticle, const Vec3& slavePosition)
                {
                    const int slaveGeometryIndex =
                        slaveParticle.template get<LevelSetParticle::GeometryIndexField>();
                    const auto slaveGeometry = geometries.geometries.row(slaveGeometryIndex);
                    const Real slaveBoundingRadius = slaveGeometry.get<LevelSetGeometry::BoundingRadiusField>();
                    const Real slaveInverseMass = slaveParticle.template get<PointMass::InverseMassField>();
                    if (!isContactPairOwner(
                            masterParticleIndex, slaveParticleIndex, masterBoundingRadius, slaveBoundingRadius,
                            slaveInverseMass) ||
                        !hasBoundingSphereOverlap(
                            masterPosition, slavePosition, bufferedMasterRadius,
                            slaveGeometry.get<LevelSetGeometry::SearchBoundingRadiusField>()))
                    {
                        return;
                    }
                    const auto envelopeAxis = particleSkin > 0 && slaveInverseMass == 0
                        ? slaveGeometry.get<LevelSetGeometry::VerletEnvelopeAxisField>()
                        : LevelSetVerletEnvelopeAxis::None;
                    const Quaternion slaveOrientation = slaveParticle.template get<RigidBody::OrientationField>();
                    const bool overlapsSlave = envelopeAxis != LevelSetVerletEnvelopeAxis::None
                        ? overlapsLevelSetVerletEnvelope(
                            masterPosition, slavePosition, slaveOrientation,
                            slaveGeometry.get<LevelSetGeometry::VerletEnvelopeBoundsField>(), envelopeAxis,
                            slaveGeometry.get<LevelSetGeometry::VerletEnvelopeBoundingRadiusField>(),
                            bufferedMasterRadius)
                        : overlapsLevelSetGridBounds(
                            masterPosition, slavePosition, slaveOrientation,
                            slaveGeometry.get<LevelSetGeometry::GridOriginField>(),
                            slaveGeometry.get<LevelSetGeometry::GridNodeCountsPerAxisField>(),
                            slaveGeometry.get<LevelSetGeometry::GridSpacingField>(), bufferedMasterRadius);
                    if (!overlapsSlave)
                    {
                        return;
                    }
                    if (writeNeighborRows)
                    {
                        const auto neighbor = particleNeighbors.row(firstNeighborRow + masterNeighborCount);
                        neighbor.get<LevelSetParticleNeighbor::NeighborParticleIndexField>() = slaveParticleIndex;
                        neighbor.get<LevelSetParticleNeighbor::TotalContactAreaField>() = 0;
                        neighbor.get<LevelSetParticleNeighbor::TotalPenetratingNodeAreaField>() = 0;
                    }
                    ++masterNeighborCount;
                },
                bufferedMasterRadius, masterGridLevelIndex, domainLength, periodicAxes);
            if (!writeNeighborRows)
            {
                masterNeighborRange.get<NeighborRange::CountField>() = masterNeighborCount;
            }
        }

        /// Finds a previous spring displacement using its global master node and slave particle indices.
        /// @return Tangential displacement in world coordinates [m], or zero on a miss.
        __device__ Vec3 findPreviousTangentialSpringDeformation(
            const ContactHistoryRangeStorage::ConstDeviceView& contactHistoryRanges,
            const LevelSetContactHistoryStorage::ConstDeviceView& contactHistories,
            int globalSurfaceNodeIndex,
            int slaveParticleIndex)
        {
            const int historyEndOffset =
                contactHistoryRanges.get<ContactHistoryRange::EndOffsetField>(globalSurfaceNodeIndex);
            const int historyBeginOffset = globalSurfaceNodeIndex == 0 ? 0
                : contactHistoryRanges.get<ContactHistoryRange::EndOffsetField>(globalSurfaceNodeIndex - 1);
            for (int historyRow = historyBeginOffset; historyRow < historyEndOffset; ++historyRow)
            {
                const auto history = contactHistories.row(historyRow);
                if (history.get<LevelSetContactHistory::SlaveParticleIndexField>() == slaveParticleIndex)
                {
                    return history.get<LevelSetContactHistory::TangentialSpringDeformationField>();
                }
            }
            return Vec3::zero();
        }

        /// Counts node contacts and sums areas, or fills the scanned node ranges with contact records.
        /// @param writeContactRows False to accumulate total and penetrating areas. True to fill rows and restore springs.
        __global__ void detectLevelSetNodeContactsKernel(
            NeighborRangeStorage::DeviceView nodeContactRanges,
            LevelSetContactStorage::DeviceView contacts,
            LevelSetParticleNeighborStorage::DeviceView particleNeighbors,
            NeighborRangeStorage::ConstDeviceView particleNeighborRanges,
            GlobalSurfaceNodeStorage::ConstDeviceView globalSurfaceNodes,
            LevelSetParticleStorage::ConstDeviceView levelSetParticles,
            GeometryStorage::DeviceView geometries,
            ContactHistoryRangeStorage::ConstDeviceView contactHistoryRanges,
            LevelSetContactHistoryStorage::ConstDeviceView contactHistories,
            const int* activeGlobalSurfaceNodeIndices,
            const int* surfaceNodeParticleNeighborRowIndices,
            int searchNodeCount,
            Vec3 minimumBoundary,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            bool writeContactRows)
        {
            const int searchNodeIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (searchNodeIndex >= searchNodeCount)
            {
                return;
            }
            const bool usesSurfaceNodeNeighbors = activeGlobalSurfaceNodeIndices != nullptr;
            const int globalSurfaceNodeIndex = usesSurfaceNodeNeighbors
                ? activeGlobalSurfaceNodeIndices[searchNodeIndex] : searchNodeIndex;
            const auto nodeContactRange = nodeContactRanges.row(globalSurfaceNodeIndex);
            if (writeContactRows && nodeContactRange.get<NeighborRange::CountField>() == 0)
            {
                return;
            }
            const auto globalSurfaceNode = globalSurfaceNodes.row(globalSurfaceNodeIndex);
            const int masterParticleIndex = globalSurfaceNode.get<GlobalSurfaceNode::OwnerParticleIndexField>();
            const int neighborRangeIndex = usesSurfaceNodeNeighbors ? searchNodeIndex : masterParticleIndex;
            const auto masterNeighborRange = particleNeighborRanges.row(neighborRangeIndex);
            const int masterNeighborCount = masterNeighborRange.get<NeighborRange::CountField>();
            if (!writeContactRows && masterNeighborCount == 0)
            {
                nodeContactRange.get<NeighborRange::CountField>() = 0;
                return;
            }
            const int neighborEndOffset = masterNeighborRange.get<NeighborRange::EndOffsetField>();
            const int neighborBeginOffset = neighborEndOffset - masterNeighborCount;
            const auto masterParticle = levelSetParticles.row(masterParticleIndex);
            const auto geometrySurfaceNode = geometries.surfaceNodes.row(
                globalSurfaceNode.get<GlobalSurfaceNode::GeometrySurfaceNodeIndexField>());
            const Vec3 masterPosition = masterParticle.get<PointMass::PositionField>();
            const Vec3 nodeWorldPosition = masterPosition + rotateUnit(
                masterParticle.get<RigidBody::OrientationField>(),
                geometrySurfaceNode.get<SurfaceNode::LocalPositionField>());
            const Real surfaceNodeArea = geometrySurfaceNode.get<SurfaceNode::AreaField>();
            const int firstContactRow = writeContactRows
                ? nodeContactRange.get<NeighborRange::EndOffsetField>()
                    - nodeContactRange.get<NeighborRange::CountField>()
                : 0;
            const bool usesPeriodicBoundaries = hasPeriodicAxes(periodicAxes);
            int nodeContactCount = 0;
            for (int candidateIndex = neighborBeginOffset; candidateIndex < neighborEndOffset; ++candidateIndex)
            {
                const int neighborRow = usesSurfaceNodeNeighbors
                    ? surfaceNodeParticleNeighborRowIndices[candidateIndex] : candidateIndex;
                const auto neighbor = particleNeighbors.row(neighborRow);
                const int slaveParticleIndex = neighbor.get<LevelSetParticleNeighbor::NeighborParticleIndexField>();
                const auto slaveParticle = levelSetParticles.row(slaveParticleIndex);
                const int slaveGeometryIndex = slaveParticle.get<LevelSetParticle::GeometryIndexField>();
                const auto slaveGeometry = geometries.geometries.row(slaveGeometryIndex);
                Vec3 slavePosition = slaveParticle.get<PointMass::PositionField>();
                if (usesPeriodicBoundaries)
                {
                    cuda::std::array<int, 3> slaveImageIndex{};
                    slavePosition = computePeriodicSlavePosition(
                        slaveImageIndex, masterPosition, slavePosition, minimumBoundary, domainLength, periodicAxes);
                }
                const Quaternion slaveOrientation = slaveParticle.get<RigidBody::OrientationField>();
                Vec3 cellFraction, contactPoint, contactNormal;
                Real cornerSignedDistances[8], overlap;
                if (!sampleSlaveLevelSetCell(
                    cellFraction, cornerSignedDistances,
                    nodeWorldPosition,
                    slavePosition, slaveOrientation,
                    geometries, slaveGeometryIndex,
                    0) ||
                    !detectLevelSetNodeContact(
                        contactPoint, contactNormal, overlap,
                        nodeWorldPosition, slaveOrientation,
                        cellFraction, cornerSignedDistances,
                        slaveGeometry.get<LevelSetGeometry::InverseGridSpacingField>()))
                {
                    continue;
                }
                if (writeContactRows)
                {
                    const auto contact = contacts.row(firstContactRow + nodeContactCount);
                    contact.get<Contact::MasterParticleIndexField>() = masterParticleIndex;
                    contact.get<Contact::SlaveParticleIndexField>() = slaveParticleIndex;
                    contact.get<Contact::PointField>() = contactPoint;
                    contact.get<Contact::NormalField>() = contactNormal;
                    contact.get<Contact::OverlapField>() = overlap;
                    const Real pairEffectiveMass = computeEffectiveMass(
                        masterParticle.get<PointMass::InverseMassField>(),
                        slaveParticle.get<PointMass::InverseMassField>());
                    const Real penetratingNodeArea = overlap > 0 ? surfaceNodeArea : 0;
                    const Real totalPenetratingNodeArea =
                        neighbor.get<LevelSetParticleNeighbor::TotalPenetratingNodeAreaField>();
                    contact.get<Contact::EffectiveMassField>() = computeLevelSetNodeEffectiveMass(
                        pairEffectiveMass, penetratingNodeArea, totalPenetratingNodeArea);
                    contact.get<Contact::ForceField>() = Vec3::zero();
                    contact.get<Contact::NormalForceMagnitudeField>() = 0;
                    contact.get<Contact::NormalElasticEnergyField>() = 0;
                    contact.get<LevelSetContact::GlobalSurfaceNodeIndexField>() = globalSurfaceNodeIndex;
                    contact.get<LevelSetContact::AreaField>() = surfaceNodeArea;
                    contact.get<LevelSetContact::TangentialElasticEnergyField>() = 0;
                    contact.get<LevelSetContact::TangentialSpringDeformationField>() =
                        findPreviousTangentialSpringDeformation(
                            contactHistoryRanges, contactHistories,
                            globalSurfaceNodeIndex, slaveParticleIndex);
                }
                else
                {
                    // The count pass completes both area totals before the fill pass assigns nodal masses.
                    atomicAdd(&neighbor.get<LevelSetParticleNeighbor::TotalContactAreaField>(), surfaceNodeArea);
                    if (overlap > 0)
                    {
                        atomicAdd(&neighbor.get<LevelSetParticleNeighbor::TotalPenetratingNodeAreaField>(),
                                  surfaceNodeArea);
                    }
                }
                ++nodeContactCount;
            }
            if (!writeContactRows)
            {
                nodeContactRange.get<NeighborRange::CountField>() = nodeContactCount;
            }
        }

        using LevelSetParticleVerletReferenceStorage = HostDeviceStorage<LevelSetParticleVerletReferencePose>;
        using SurfaceNodeNeighborIndexField = LevelSetParticleSurfaceNodeNeighborStorage::Index::ValueField;

        /// Allocates scratch space whose release is ordered after use on the supplied stream.
        auto allocateVerletSearchBufferDevice(std::size_t bytes, cudaStream_t stream)
        {
            void* data{};
            throwOnCudaError(cudaMallocAsync(&data, bytes, stream));
            const auto release = [stream](void* pointer)
            {
                cudaFreeAsync(pointer, stream);
            };
            return std::unique_ptr<void, decltype(release)>(data, release);
        }

        /// Reduces the squared center displacement over all spheres, including prescribed infinite-mass slaves.
        __global__ void computeSphereSphereVerletDisplacementKernel(
            const Vec3* positions,
            const Vec3* referencePositions,
            std::size_t sphereCount,
            unsigned long long* maximumDisplacementSquared)
        {
            using BlockReduction = cub::BlockReduce<Real, k_threadsPerBlock>;
            __shared__ BlockReduction::TempStorage reduction;
            const auto sphereIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const Real displacementSquared = sphereIndex < sphereCount
                ? distanceSquared(positions[sphereIndex], referencePositions[sphereIndex]) : 0;
            const auto maximum = [](Real first, Real second)
            {
                return detail::max(first, second);
            };
            const Real blockMaximum = BlockReduction(reduction).Reduce(displacementSquared, maximum);
            if (threadIdx.x == 0)
            {
                // Nonnegative double values have the same order as their unsigned bit representations.
                atomicMax(
                    maximumDisplacementSquared, static_cast<unsigned long long>(__double_as_longlong(blockMaximum)));
            }
        }

        /// Tests whether the current center motion can consume the buffered pair reach.
        bool needsSphereSphereVerletRebuild(
            const SphereSphereVerletStorage& neighbors,
            const SphereStorage& spheres,
            Real skin,
            cudaStream_t stream)
        {
            if (!neighbors.hasValidNeighbors())
            {
                return true;
            }

            Real maximumDisplacementSquared{};
            const auto buffer = allocateVerletSearchBufferDevice(sizeof(maximumDisplacementSquared), stream);
            auto* maximumDevice = static_cast<unsigned long long*>(buffer.get());
            throwOnCudaError(cudaMemsetAsync(maximumDevice, 0, sizeof(maximumDisplacementSquared), stream));
            const auto positions = spheres.device<PointMass::PositionField>();
            const auto referencePositions = neighbors.referencePositions().device<SphereSphereReferencePositionField>();
            computeSphereSphereVerletDisplacementKernel<<<
                computeBlockCount(static_cast<int>(positions.size)), k_threadsPerBlock, 0, stream>>>(
                positions.data, referencePositions.data, positions.size, maximumDevice);
            throwOnCudaError(cudaGetLastError());
            throwOnCudaError(cudaMemcpyAsync(
                &maximumDisplacementSquared, maximumDevice, sizeof(maximumDisplacementSquared),
                cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaStreamSynchronize(stream));
            const Real halfSkin = 0.5 * skin;
            return maximumDisplacementSquared >= halfSkin * halfSkin;
        }

        /// Counts or writes one owner's buffered slave sphere indices at its current reference position.
        /// @tparam t_writeNeighborRows True to fill previously scanned owner ranges.
        template <bool t_writeNeighborRows>
        __global__ void buildSphereSphereVerletNeighborsKernel(
            NeighborRangeStorage::DeviceView neighborRanges,
            SphereSphereSlaveIndexStorage::DeviceView slaveSphereIndices,
            SphereStorage::ConstDeviceView spheres,
            SpatialGridStorage::SpatialGridView sphereGrid,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            Real skin)
        {
            const int sortedParticleRow = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (sortedParticleRow >= static_cast<int>(spheres.size))
            {
                return;
            }
            const int masterParticleIndex =
                sphereGrid.sortedParticles.get<SortedGridParticle::ParticleIndexField>(sortedParticleRow);
            const auto masterSphere = spheres.row(masterParticleIndex);
            const auto neighborRange = neighborRanges.row(masterParticleIndex);
            int nextNeighborRow = 0;
            if constexpr (t_writeNeighborRows)
            {
                const int neighborCount = neighborRange.get<NeighborRange::CountField>();
                if (neighborCount == 0)
                {
                    return;
                }
                nextNeighborRow = neighborRange.get<NeighborRange::EndOffsetField>() - neighborCount;
            }
            else if (masterSphere.get<PointMass::InverseMassField>() == 0)
            {
                neighborRange.get<NeighborRange::CountField>() = 0;
                return;
            }

            const Vec3 masterPosition = masterSphere.get<PointMass::PositionField>();
            const Real masterRadius = masterSphere.get<Sphere::RadiusField>();
            const Real searchRadius = masterRadius + skin;
            const int masterGridLevel = findParticleSearchGridLevel(sphereGrid, sortedParticleRow);
            visitContactCandidates(
                sphereGrid, spheres, masterPosition,
                [&](int slaveParticleIndex, const auto& slaveSphere, const Vec3& slavePosition)
                {
                    const Real slaveRadius = slaveSphere.template get<Sphere::RadiusField>();
                    if (isContactPairOwner(
                            masterParticleIndex, slaveParticleIndex, masterRadius, slaveRadius,
                            slaveSphere.template get<PointMass::InverseMassField>()) &&
                        hasBoundingSphereOverlap(masterPosition, slavePosition, searchRadius, slaveRadius))
                    {
                        // Distinct coincident spheres may separate into a valid contact before the next rebuild.
                        if constexpr (t_writeNeighborRows)
                        {
                            slaveSphereIndices.get<SphereSphereSlaveIndexField>(nextNeighborRow) = slaveParticleIndex;
                        }
                        ++nextNeighborRow;
                    }
                },
                searchRadius, masterGridLevel, domainLength, periodicAxes);
            if constexpr (!t_writeNeighborRows)
            {
                neighborRange.get<NeighborRange::CountField>() = nextNeighborRow;
            }
        }

        /// Replaces sphere candidate ranges and snapshots all current centers on the search stream.
        void launchBuildSphereSphereVerletNeighbors(
            SphereSphereVerletStorage& neighbors,
            const SphereStorage& spheres,
            const SpatialGridStorage::SpatialGridView& sphereGrid,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            Real skin,
            cudaStream_t stream)
        {
            auto& neighborRanges = neighbors.neighborRanges();
            auto& slaveSphereIndices = neighbors.slaveSphereIndices();
            const auto sphereView = spheres.readOnlyDevice();
            const auto neighborRangeView = neighborRanges.device();
            const int blockCount = computeBlockCount(static_cast<int>(sphereView.size));
            buildSphereSphereVerletNeighborsKernel<false><<<blockCount, k_threadsPerBlock, 0, stream>>>(
                neighborRangeView, {}, sphereView, sphereGrid, domainLength, periodicAxes, skin);
            throwOnCudaError(cudaGetLastError());
            NeighborRange::launchComputePrefixSumOnDevice(neighborRanges, stream);
            const int neighborCount = NeighborRange::downloadTotalCount(neighborRanges, stream);
            slaveSphereIndices.resizeRowsDevice(static_cast<std::size_t>(neighborCount), stream);
            if (neighborCount > 0)
            {
                buildSphereSphereVerletNeighborsKernel<true><<<blockCount, k_threadsPerBlock, 0, stream>>>(
                    neighborRangeView, slaveSphereIndices.device(), sphereView, sphereGrid,
                    domainLength, periodicAxes, skin);
                throwOnCudaError(cudaGetLastError());
            }
            const auto referencePositions = neighbors.referencePositions().device<SphereSphereReferencePositionField>();
            const auto positions = spheres.device<PointMass::PositionField>();
            throwOnCudaError(cudaMemcpyAsync(
                referencePositions.data, positions.data, positions.size * sizeof(Vec3),
                cudaMemcpyDeviceToDevice, stream));
        }

        /// Reads the total from a nonempty scanned range and checks the overflow sentinel.
        int downloadLevelSetParticleSurfaceNodeNeighborCount(const NeighborRangeStorage& ranges, cudaStream_t stream)
        {
            const auto offsets = ranges.device<NeighborRange::EndOffsetField>();
            int count{};
            throwOnCudaError(cudaMemcpyAsync(
                &count, offsets.data + offsets.size - 1, sizeof(count), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaStreamSynchronize(stream));
            if (count < 0)
            {
                throw std::range_error("The level-set particle surface-node neighbor count exceeds the supported range.");
            }
            return count;
        }

        /// Replaces particle neighbor ranges and rows by count, scan, and fill.
        void launchBuildLevelSetParticleNeighbors(
            LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage::ConstDeviceView& levelSetParticles,
            const GeometryStorage::DeviceView& geometries,
            const SpatialGridStorage::SpatialGridView& levelSetGrid,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            Real particleSkin,
            cudaStream_t stream)
        {
            auto& particleNeighborRanges = interactions.particleNeighborRanges();
            const auto particleNeighborRangeView = particleNeighborRanges.device();
            const int particleCount = static_cast<int>(levelSetParticles.size);
            if (particleCount > 0)
            {
                findLevelSetParticleNeighborsKernel<<<computeBlockCount(particleCount), k_threadsPerBlock, 0, stream>>>(
                    particleNeighborRangeView, {}, levelSetParticles, geometries, levelSetGrid,
                    domainLength, periodicAxes, particleSkin, false);
            }
            NeighborRange::launchComputePrefixSumOnDevice(particleNeighborRanges, stream);
            const int neighborCount = interactions.downloadParticleNeighborCount(stream);
            interactions.particleNeighbors().resizeRowsDevice(neighborCount, stream);
            if (neighborCount > 0)
            {
                findLevelSetParticleNeighborsKernel<<<computeBlockCount(particleCount), k_threadsPerBlock, 0, stream>>>(
                    particleNeighborRangeView, interactions.particleNeighbors().device(),
                    levelSetParticles, geometries, levelSetGrid,
                    domainLength, periodicAxes, particleSkin, true);
                throwOnCudaError(cudaGetLastError());
            }
        }

        /// Records the poses used to build a candidate layer on the device.
        void snapshotLevelSetParticleNeighborReferences(
            LevelSetParticleVerletReferenceStorage& references,
            const LevelSetParticleStorage& levelSetParticles,
            std::size_t particleCount,
            cudaStream_t stream)
        {
            references.resizeRowsDevice(particleCount, stream);
            if (particleCount == 0)
            {
                return;
            }
            const auto referencePositions = references.device<LevelSetParticleVerletReferencePose::PositionField>();
            const auto referenceOrientations = references.device<LevelSetParticleVerletReferencePose::OrientationField>();
            throwOnCudaError(cudaMemcpyAsync(
                referencePositions.data, levelSetParticles.device<PointMass::PositionField>().data,
                particleCount * sizeof(Vec3), cudaMemcpyDeviceToDevice, stream));
            throwOnCudaError(cudaMemcpyAsync(
                referenceOrientations.data, levelSetParticles.device<RigidBody::OrientationField>().data,
                particleCount * sizeof(Quaternion), cudaMemcpyDeviceToDevice, stream));
        }

        /// Reduces the maximum displacement of master and slave extents for each valid candidate layer.
        /// @param[out] maxima Four nonnegative doubles in bitwise order, one per layer and pair role.
        __global__ void reduceLevelSetParticleNeighborDisplacementsKernel(
            LevelSetParticleStorage::ConstDeviceView levelSetParticles,
            GeometryStorage::DeviceView geometries,
            LevelSetParticleVerletReferenceStorage::ConstDeviceView particleReferences,
            LevelSetParticleVerletReferenceStorage::ConstDeviceView surfaceNodeReferences,
            unsigned long long* maxima)
        {
            constexpr int k_warpThreads = 32;
            constexpr int k_blockWarps = k_threadsPerBlock / k_warpThreads;
            __shared__ Real warpMaxima[4][k_blockWarps];

            // Order is particle master, particle slave, surface-node master, surface-node slave.
            const int particleIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            Real displacements[4]{};
            if (particleIndex < levelSetParticles.size)
            {
                const auto particle = levelSetParticles.row(particleIndex);
                const auto geometry = geometries.geometries.row(particle.get<LevelSetParticle::GeometryIndexField>());
                const Vec3 position = particle.get<PointMass::PositionField>();
                const Quaternion orientation = particle.get<RigidBody::OrientationField>();
                const bool canOwnContact = particle.get<PointMass::InverseMassField>() != 0;
                const auto envelopeAxis = canOwnContact ? LevelSetVerletEnvelopeAxis::None
                    : geometry.get<LevelSetGeometry::VerletEnvelopeAxisField>();
                const Real slaveRadius = envelopeAxis != LevelSetVerletEnvelopeAxis::None
                    ? geometry.get<LevelSetGeometry::VerletEnvelopeBoundingRadiusField>()
                    : geometry.get<LevelSetGeometry::GridBoundingRadiusField>();
                const auto computeSlaveDisplacement = [&](
                    const Vec3& referencePosition,
                    const Quaternion& referenceOrientation)
                {
                    return envelopeAxis != LevelSetVerletEnvelopeAxis::None
                        ? computeLevelSetParticleVerletEnvelopeDisplacement(
                            position, referencePosition, orientation, referenceOrientation, envelopeAxis, slaveRadius)
                        : computeLevelSetParticleVerletPointDisplacement(
                            position, referencePosition, orientation, referenceOrientation, slaveRadius);
                };
                const auto particleReference = particleReferences.row(particleIndex);
                const Vec3 referencePosition = particleReference.get<LevelSetParticleVerletReferencePose::PositionField>();
                const Quaternion referenceOrientation =
                    particleReference.get<LevelSetParticleVerletReferencePose::OrientationField>();
                if (canOwnContact)
                {
                    displacements[0] = norm(position - referencePosition);
                }
                displacements[1] = computeSlaveDisplacement(referencePosition, referenceOrientation);
                if (surfaceNodeReferences.size != 0)
                {
                    const auto nodeReference = surfaceNodeReferences.row(particleIndex);
                    const Vec3 nodeReferencePosition = nodeReference.get<LevelSetParticleVerletReferencePose::PositionField>();
                    const Quaternion nodeReferenceOrientation =
                        nodeReference.get<LevelSetParticleVerletReferencePose::OrientationField>();
                    if (canOwnContact)
                    {
                        displacements[2] = computeLevelSetParticleVerletPointDisplacement(
                            position, nodeReferencePosition, orientation, nodeReferenceOrientation,
                            geometry.get<LevelSetGeometry::BoundingRadiusField>());
                    }
                    displacements[3] = computeSlaveDisplacement(nodeReferencePosition, nodeReferenceOrientation);
                }
            }

            // Every launch uses complete warps, including those with inactive trailing particle lanes.
            const int lane = threadIdx.x % k_warpThreads;
            const int warp = threadIdx.x / k_warpThreads;
            for (int role = 0; role < 4; ++role)
            {
                Real maximum = displacements[role];
                for (int offset = k_warpThreads / 2; offset > 0; offset /= 2)
                {
                    maximum = detail::max(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
                }
                if (lane == 0)
                {
                    warpMaxima[role][warp] = maximum;
                }
            }
            __syncthreads();
            if (threadIdx.x < 4)
            {
                Real maximum = 0;
                for (int warpIndex = 0; warpIndex < k_blockWarps; ++warpIndex)
                {
                    maximum = detail::max(maximum, warpMaxima[threadIdx.x][warpIndex]);
                }
                // IEEE nonnegative double encodings increase in the same order as their numeric values.
                if (maximum > 0)
                {
                    atomicMax(maxima + threadIdx.x, static_cast<unsigned long long>(__double_as_longlong(maximum)));
                }
            }
        }

        /// Determines which candidate layers have consumed their expansion budgets.
        void checkLevelSetParticleNeighborDisplacements(
            bool& rebuildParticleNeighbors,
            bool& rebuildSurfaceNodeNeighbors,
            const LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage::ConstDeviceView& levelSetParticles,
            const GeometryStorage::DeviceView& geometries,
            Real particleSkin,
            Real surfaceNodeSkin,
            cudaStream_t stream)
        {
            if (levelSetParticles.size == 0 || rebuildParticleNeighbors)
            {
                return;
            }
            static_assert(sizeof(Real) == sizeof(unsigned long long));
            Real maxima[4]{};
            const auto maximaDevice = allocateVerletSearchBufferDevice(sizeof(maxima), stream);
            throwOnCudaError(cudaMemsetAsync(maximaDevice.get(), 0, sizeof(maxima), stream));
            const auto surfaceNodeReferences = surfaceNodeSkin > 0 && !rebuildSurfaceNodeNeighbors
                ? interactions.surfaceNodeNeighborReferencePoses().readOnlyDevice()
                : LevelSetParticleVerletReferenceStorage::ConstDeviceView{LevelSetParticleVerletReferenceStorage::DeviceView{}};
            reduceLevelSetParticleNeighborDisplacementsKernel<<<
                computeBlockCount(static_cast<int>(levelSetParticles.size)), k_threadsPerBlock, 0, stream>>>(
                levelSetParticles, geometries,
                interactions.particleNeighborReferencePoses().readOnlyDevice(), surfaceNodeReferences,
                static_cast<unsigned long long*>(maximaDevice.get()));
            throwOnCudaError(cudaGetLastError());
            throwOnCudaError(cudaMemcpyAsync(maxima, maximaDevice.get(), sizeof(maxima), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaStreamSynchronize(stream));
            rebuildParticleNeighbors = maxima[0] + maxima[1] >= particleSkin;
            rebuildSurfaceNodeNeighbors = surfaceNodeSkin > 0 &&
                (rebuildSurfaceNodeNeighbors || rebuildParticleNeighbors || maxima[2] + maxima[3] >= surfaceNodeSkin);
        }

        /// Tests the buffered slave sphere, then its envelope or the nearby cells' existing SDF corner samples.
        __device__ bool canLevelSetParticleSurfaceNodeReachContact(
            const Vec3& nodeWorldPosition,
            const Vec3& slavePosition,
            const Quaternion& slaveOrientation,
            const GeometryStorage::DeviceView& geometries,
            int geometryIndex,
            Real surfaceNodeSkin,
            bool isInfiniteMassSlave)
        {
            const auto geometry = geometries.geometries.row(geometryIndex);
            if (!hasBoundingSphereOverlap(
                    nodeWorldPosition, slavePosition, surfaceNodeSkin,
                    geometry.get<LevelSetGeometry::SearchBoundingRadiusField>()))
            {
                return false;
            }
            const auto envelopeAxis = isInfiniteMassSlave ? geometry.get<LevelSetGeometry::VerletEnvelopeAxisField>()
                : LevelSetVerletEnvelopeAxis::None;
            if (envelopeAxis != LevelSetVerletEnvelopeAxis::None)
            {
                // Cache every reachable part of the envelope so that a spin may expose a different active cell.
                return overlapsLevelSetVerletEnvelope(
                    nodeWorldPosition, slavePosition, slaveOrientation,
                    geometry.get<LevelSetGeometry::VerletEnvelopeBoundsField>(), envelopeAxis,
                    geometry.get<LevelSetGeometry::VerletEnvelopeBoundingRadiusField>(), surfaceNodeSkin);
            }
            const auto& gridCounts = geometry.get<LevelSetGeometry::GridNodeCountsPerAxisField>();
            FixedArray<int, 3> lowerCell{}, upperCell{};
            if (!computeLevelSetParticleContactCellBounds(
                    lowerCell, upperCell, nodeWorldPosition, slavePosition, slaveOrientation,
                    geometry.get<LevelSetGeometry::GridOriginField>(), gridCounts,
                    geometry.get<LevelSetGeometry::GridSpacingField>(),
                    geometry.get<LevelSetGeometry::InverseGridSpacingField>(), surfaceNodeSkin))
            {
                return false;
            }

            const int rowStride = gridCounts[0];
            const int planeStride = rowStride * gridCounts[1];
            const int geometryOffset = geometry.get<LevelSetGeometry::SignedDistanceOffsetField>();
            for (int z = lowerCell[2]; z <= upperCell[2]; ++z)
            {
                for (int y = lowerCell[1]; y <= upperCell[1]; ++y)
                {
                    for (int x = lowerCell[0]; x <= upperCell[0]; ++x)
                    {
                        const int firstCorner = geometryOffset + z * planeStride + y * rowStride + x;
                        Real corners[8];
                        for (int corner = 0; corner < 8; ++corner)
                        {
                            const int cornerIndex = firstCorner + (corner & 1) +
                                ((corner & 2) != 0 ? rowStride : 0) + ((corner & 4) != 0 ? planeStride : 0);
                            corners[corner] = geometries.signedDistances.get<SignedDistance::ValueField>(cornerIndex);
                        }
                        if (canLevelSetParticleContactCellContainContact(corners))
                        {
                            return true;
                        }
                    }
                }
            }
            return false;
        }

        /// Counts buffered candidates per global surface node or fills the compact rows selected from those counts.
        __global__ void buildLevelSetParticleSurfaceNodeNeighborsKernel(
            int* candidateCountsByGlobalSurfaceNode,
            int* surfaceNodeParticleNeighborRowIndices,
            const int* activeGlobalSurfaceNodeIndices,
            const int* surfaceNodeNeighborEndOffsets,
            NeighborRangeStorage::ConstDeviceView particleNeighborRanges,
            LevelSetParticleNeighborStorage::ConstDeviceView particleNeighbors,
            GlobalSurfaceNodeStorage::ConstDeviceView globalSurfaceNodes,
            LevelSetParticleStorage::ConstDeviceView levelSetParticles,
            GeometryStorage::DeviceView geometries,
            Vec3 minimumBoundary,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            int searchNodeCount,
            Real surfaceNodeSkin)
        {
            const int searchNodeIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (searchNodeIndex >= searchNodeCount)
            {
                return;
            }
            const bool writeNeighborRows = activeGlobalSurfaceNodeIndices != nullptr;
            const int globalSurfaceNodeIndex = writeNeighborRows
                ? activeGlobalSurfaceNodeIndices[searchNodeIndex] : searchNodeIndex;
            const auto globalSurfaceNode = globalSurfaceNodes.row(globalSurfaceNodeIndex);
            const int masterParticleIndex = globalSurfaceNode.get<GlobalSurfaceNode::OwnerParticleIndexField>();
            const auto masterNeighborRange = particleNeighborRanges.row(masterParticleIndex);
            const int masterNeighborCount = masterNeighborRange.get<NeighborRange::CountField>();
            if (masterNeighborCount == 0)
            {
                if (!writeNeighborRows)
                {
                    candidateCountsByGlobalSurfaceNode[globalSurfaceNodeIndex] = 0;
                }
                return;
            }

            const int neighborEndOffset = masterNeighborRange.get<NeighborRange::EndOffsetField>();
            const int neighborBeginOffset = neighborEndOffset - masterNeighborCount;
            const auto masterParticle = levelSetParticles.row(masterParticleIndex);
            const Vec3 masterPosition = masterParticle.get<PointMass::PositionField>();
            const Vec3 localNodePosition = geometries.surfaceNodes.get<SurfaceNode::LocalPositionField>(
                globalSurfaceNode.get<GlobalSurfaceNode::GeometrySurfaceNodeIndexField>());
            const Vec3 nodeWorldPosition = masterPosition +
                rotateUnit(masterParticle.get<RigidBody::OrientationField>(), localNodePosition);
            const int firstNeighborIndex = writeNeighborRows
                ? surfaceNodeNeighborEndOffsets[searchNodeIndex] -
                    candidateCountsByGlobalSurfaceNode[globalSurfaceNodeIndex] : 0;
            const bool usesPeriodicBoundaries = hasPeriodicAxes(periodicAxes);
            int count = 0;
            for (int neighborRow = neighborBeginOffset; neighborRow < neighborEndOffset; ++neighborRow)
            {
                const int slaveParticleIndex =
                    particleNeighbors.get<LevelSetParticleNeighbor::NeighborParticleIndexField>(neighborRow);
                const auto slaveParticle = levelSetParticles.row(slaveParticleIndex);
                Vec3 slavePosition = slaveParticle.get<PointMass::PositionField>();
                if (usesPeriodicBoundaries)
                {
                    cuda::std::array<int, 3> slaveImageIndex{};
                    slavePosition = computePeriodicSlavePosition(
                        slaveImageIndex, masterPosition, slavePosition, minimumBoundary, domainLength, periodicAxes);
                }
                if (canLevelSetParticleSurfaceNodeReachContact(
                        nodeWorldPosition, slavePosition, slaveParticle.get<RigidBody::OrientationField>(),
                        geometries, slaveParticle.get<LevelSetParticle::GeometryIndexField>(), surfaceNodeSkin,
                        slaveParticle.get<PointMass::InverseMassField>() == 0))
                {
                    if (writeNeighborRows)
                    {
                        surfaceNodeParticleNeighborRowIndices[firstNeighborIndex + count] = neighborRow;
                    }
                    ++count;
                }
            }
            if (!writeNeighborRows)
            {
                candidateCountsByGlobalSurfaceNode[globalSurfaceNodeIndex] = count;
            }
        }

        /// Gathers candidate counts for the selected global surface-node rows.
        __global__ void gatherLevelSetParticleSurfaceNodeNeighborCountsKernel(
            int* surfaceNodeNeighborCounts,
            const int* activeGlobalSurfaceNodeIndices,
            const int* candidateCountsByGlobalSurfaceNode,
            int activeSurfaceNodeCount)
        {
            const int activeNodeIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (activeNodeIndex < activeSurfaceNodeCount)
            {
                surfaceNodeNeighborCounts[activeNodeIndex] =
                    candidateCountsByGlobalSurfaceNode[activeGlobalSurfaceNodeIndices[activeNodeIndex]];
            }
        }

        /// Builds sparse node ranges and candidate rows using two bounded passes over the particle neighbor rows.
        void launchBuildLevelSetParticleSurfaceNodeNeighbors(
            LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage::ConstDeviceView& levelSetParticles,
            const GeometryStorage::DeviceView& geometries,
            const Vec3& minimumBoundary,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            Real surfaceNodeSkin,
            cudaStream_t stream)
        {
            const auto globalSurfaceNodes = interactions.globalSurfaceNodes().readOnlyDevice();
            const auto particleNeighbors = interactions.particleNeighbors().readOnlyDevice();
            auto& surfaceNodeNeighbors = interactions.surfaceNodeNeighbors();
            auto& activeGlobalSurfaceNodeIndices = surfaceNodeNeighbors.activeGlobalSurfaceNodeIndices();
            auto& surfaceNodeNeighborRanges = surfaceNodeNeighbors.nodeNeighborRanges();
            auto& surfaceNodeParticleNeighborRows = surfaceNodeNeighbors.particleNeighborRowIndices();
            const auto surfaceNodeCount = globalSurfaceNodes.size;
            if (surfaceNodeCount == 0 || particleNeighbors.size == 0)
            {
                activeGlobalSurfaceNodeIndices.resizeRowsDevice(0, stream);
                surfaceNodeNeighborRanges.resizeRowsDevice(0, stream);
                surfaceNodeParticleNeighborRows.resizeRowsDevice(0, stream);
                return;
            }

            // Dense storage is limited to node counts and the temporary selection output.
            const auto countsBuffer = allocateVerletSearchBufferDevice(surfaceNodeCount * sizeof(int), stream);
            const auto selectedNodesBuffer = allocateVerletSearchBufferDevice(surfaceNodeCount * sizeof(int), stream);
            const auto selectedCountBuffer = allocateVerletSearchBufferDevice(sizeof(int), stream);
            auto* candidateCountsByGlobalSurfaceNode = static_cast<int*>(countsBuffer.get());
            auto* selectedGlobalNodes = static_cast<int*>(selectedNodesBuffer.get());
            auto* selectedNodeCount = static_cast<int*>(selectedCountBuffer.get());
            const auto particleNeighborRanges = interactions.particleNeighborRanges().readOnlyDevice();
            const int denseNodeCount = static_cast<int>(surfaceNodeCount);
            buildLevelSetParticleSurfaceNodeNeighborsKernel<<<
                computeBlockCount(denseNodeCount), k_threadsPerBlock, 0, stream>>>(
                candidateCountsByGlobalSurfaceNode, nullptr, nullptr, nullptr,
                particleNeighborRanges, particleNeighbors, globalSurfaceNodes, levelSetParticles, geometries,
                minimumBoundary, domainLength, periodicAxes, denseNodeCount, surfaceNodeSkin);
            throwOnCudaError(cudaGetLastError());

            const auto globalNodeIndices = thrust::make_counting_iterator(0);
            std::size_t workspaceBytes{};
            throwOnCudaError(cub::DeviceSelect::Flagged(
                nullptr, workspaceBytes, globalNodeIndices, candidateCountsByGlobalSurfaceNode,
                selectedGlobalNodes, selectedNodeCount, denseNodeCount, stream));
            const auto workspace = allocateVerletSearchBufferDevice(workspaceBytes, stream);
            throwOnCudaError(cub::DeviceSelect::Flagged(
                workspace.get(), workspaceBytes, globalNodeIndices, candidateCountsByGlobalSurfaceNode,
                selectedGlobalNodes, selectedNodeCount, denseNodeCount, stream));
            int activeNodeCount{};
            throwOnCudaError(cudaMemcpyAsync(
                &activeNodeCount, selectedNodeCount, sizeof(activeNodeCount), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaStreamSynchronize(stream));

            activeGlobalSurfaceNodeIndices.resizeRowsDevice(activeNodeCount, stream);
            surfaceNodeNeighborRanges.resizeRowsDevice(activeNodeCount, stream);
            if (activeNodeCount == 0)
            {
                surfaceNodeParticleNeighborRows.resizeRowsDevice(0, stream);
                return;
            }
            const auto selectedIndices = activeGlobalSurfaceNodeIndices.device<SurfaceNodeNeighborIndexField>();
            throwOnCudaError(cudaMemcpyAsync(selectedIndices.data, selectedGlobalNodes,
                selectedIndices.size * sizeof(int), cudaMemcpyDeviceToDevice, stream));
            gatherLevelSetParticleSurfaceNodeNeighborCountsKernel<<<
                computeBlockCount(activeNodeCount), k_threadsPerBlock, 0, stream>>>(
                surfaceNodeNeighborRanges.device<NeighborRange::CountField>().data,
                selectedIndices.data, candidateCountsByGlobalSurfaceNode, activeNodeCount);
            throwOnCudaError(cudaGetLastError());
            NeighborRange::launchComputePrefixSumOnDevice(surfaceNodeNeighborRanges, stream);

            const int candidateCount = downloadLevelSetParticleSurfaceNodeNeighborCount(surfaceNodeNeighborRanges, stream);
            surfaceNodeParticleNeighborRows.resizeRowsDevice(candidateCount, stream);
            buildLevelSetParticleSurfaceNodeNeighborsKernel<<<
                computeBlockCount(activeNodeCount), k_threadsPerBlock, 0, stream>>>(
                candidateCountsByGlobalSurfaceNode,
                surfaceNodeParticleNeighborRows.device<SurfaceNodeNeighborIndexField>().data,
                selectedIndices.data, surfaceNodeNeighborRanges.device<NeighborRange::EndOffsetField>().data,
                particleNeighborRanges, particleNeighbors, globalSurfaceNodes, levelSetParticles, geometries,
                minimumBoundary, domainLength, periodicAxes, activeNodeCount, surfaceNodeSkin);
            throwOnCudaError(cudaGetLastError());
        }

        /// Clears the new step's nodal area accumulators while keeping the cached particle pair indices.
        void clearLevelSetParticleNeighborAreas(LevelSetParticleNeighborStorage& particleNeighbors, cudaStream_t stream)
        {
            const auto totalAreas = particleNeighbors.device<LevelSetParticleNeighbor::TotalContactAreaField>();
            if (totalAreas.size != 0)
            {
                throwOnCudaError(cudaMemsetAsync(totalAreas.data, 0, totalAreas.size * sizeof(Real), stream));
                const auto penetratingAreas = particleNeighbors.device<LevelSetParticleNeighbor::TotalPenetratingNodeAreaField>();
                throwOnCudaError(cudaMemsetAsync(penetratingAreas.data, 0, penetratingAreas.size * sizeof(Real), stream));
            }
        }

        /// Produces current contacts from dense body-pair ranges or compact surface-node ranges.
        int launchDetectLevelSetParticleSurfaceNodeContacts(
            LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage::ConstDeviceView& levelSetParticles,
            const GeometryStorage::DeviceView& geometries,
            const Vec3& minimumBoundary,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            bool useSurfaceNodeNeighbors,
            cudaStream_t stream)
        {
            auto& nodeContactRanges = interactions.nodeContactRanges();
            const auto nodeContactRangeView = nodeContactRanges.device();
            const auto globalSurfaceNodes = interactions.globalSurfaceNodes().readOnlyDevice();
            const auto contactHistoryRanges = interactions.contactHistoryRanges().readOnlyDevice();
            interactions.contactHistories().ensureRowsDevice(0, stream);
            const auto contactHistories = interactions.contactHistories().readOnlyDevice();
            const auto particleNeighbors = interactions.particleNeighbors().device();
            auto& surfaceNodeNeighbors = interactions.surfaceNodeNeighbors();
            const auto neighborRanges = useSurfaceNodeNeighbors
                ? surfaceNodeNeighbors.nodeNeighborRanges().readOnlyDevice()
                : interactions.particleNeighborRanges().readOnlyDevice();
            const int* activeGlobalSurfaceNodeIndices = nullptr;
            const int* surfaceNodeParticleNeighborRowIndices = nullptr;
            int searchNodeCount = static_cast<int>(globalSurfaceNodes.size);
            if (useSurfaceNodeNeighbors)
            {
                const auto activeIndices =
                    surfaceNodeNeighbors.activeGlobalSurfaceNodeIndices().device<SurfaceNodeNeighborIndexField>();
                searchNodeCount = static_cast<int>(activeIndices.size);
                activeGlobalSurfaceNodeIndices = activeIndices.data;
                surfaceNodeParticleNeighborRowIndices =
                    surfaceNodeNeighbors.particleNeighborRowIndices().device<SurfaceNodeNeighborIndexField>().data;
            }
            const auto launchContactPass = [&](const LevelSetContactStorage::DeviceView& contacts, bool writeContactRows)
            {
                detectLevelSetNodeContactsKernel<<<computeBlockCount(searchNodeCount), k_threadsPerBlock, 0, stream>>>(
                    nodeContactRangeView, contacts, particleNeighbors, neighborRanges,
                    globalSurfaceNodes, levelSetParticles, geometries,
                    contactHistoryRanges, contactHistories,
                    activeGlobalSurfaceNodeIndices, surfaceNodeParticleNeighborRowIndices, searchNodeCount,
                    minimumBoundary, domainLength, periodicAxes, writeContactRows);
            };
            if (searchNodeCount > 0)
            {
                launchContactPass({}, false);
            }
            NeighborRange::launchComputePrefixSumOnDevice(nodeContactRanges, stream);
            const int contactCount = interactions.downloadContactCount(stream);
            if (contactCount > 0)
            {
                launchContactPass(interactions.contacts().device(), true);
            }
            return contactCount;
        }
    } // namespace

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereSphereVerletStorage& neighbors,
        SpatialGridStorage& sphereGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real skin,
        cudaStream_t stream)
    {
        const auto sphereView = spheres.readOnlyDevice();
        if (skin == 0 || sphereView.size == 0)
        {
            return launchSearchSphereSphereContacts(interactions, spheres, sphereGrid, domainLength, periodicAxes, stream);
        }
        try
        {
            if (needsSphereSphereVerletRebuild(neighbors, spheres, skin, stream))
            {
                neighbors.invalidateNeighbors();
                launchUpdateParticleGridCellMapping(sphereGrid, spheres, domainLength, periodicAxes, stream);
                launchBuildSphereSphereVerletNeighbors(
                    neighbors, spheres, sphereGrid.readOnlyDevice(), domainLength, periodicAxes, skin, stream);
                neighbors.markNeighborsValid();
            }
            return launchDetectSphereSphereContacts(
                interactions, sphereView, sphereGrid.readOnlyDevice(), neighbors.neighborRanges().readOnlyDevice(),
                neighbors.slaveSphereIndices().readOnlyDevice(), domainLength, periodicAxes, stream);
        }
        catch (...)
        {
            neighbors.invalidateNeighbors();
            throw;
        }
    }

    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        cudaStream_t stream)
    {
        return launchSearchLevelSetLevelSetContacts(
            interactions, levelSetParticles, geometries, levelSetGrid, {}, {}, stream);
    }

    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream)
    {
        const auto levelSetParticleView = levelSetParticles.readOnlyDevice();
        const auto geometryView = geometries.device();
        const auto levelSetGridView = levelSetGrid.readOnlyDevice();
        interactions.invalidateParticleNeighborCache();
        launchBuildLevelSetParticleNeighbors(
            interactions, levelSetParticleView, geometryView, levelSetGridView, domainLength, periodicAxes, 0, stream);
        return launchDetectLevelSetParticleSurfaceNodeContacts(
            interactions, levelSetParticleView, geometryView, levelSetGridView.minimumBoundary,
            domainLength, periodicAxes, false, stream);
    }

    int launchSearchLevelSetParticleVerletContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleSkin,
        Real surfaceNodeSkin,
        cudaStream_t stream)
    {
        const auto levelSetParticleView = levelSetParticles.readOnlyDevice();
        const auto geometryView = geometries.device();
        const auto levelSetGridView = levelSetGrid.readOnlyDevice();
        const bool useSurfaceNodeNeighbors = surfaceNodeSkin > 0;
        bool rebuildParticleNeighbors = !interactions.hasValidParticleNeighborCache();
        bool rebuildSurfaceNodeNeighbors = useSurfaceNodeNeighbors &&
            (rebuildParticleNeighbors || !interactions.hasValidSurfaceNodeNeighborCache());
        try
        {
            checkLevelSetParticleNeighborDisplacements(
                rebuildParticleNeighbors, rebuildSurfaceNodeNeighbors, interactions,
                levelSetParticleView, geometryView, particleSkin, surfaceNodeSkin, stream);
            if (rebuildParticleNeighbors)
            {
                interactions.invalidateParticleNeighborCache();
                launchBuildLevelSetParticleNeighbors(
                    interactions, levelSetParticleView, geometryView, levelSetGridView,
                    domainLength, periodicAxes, particleSkin, stream);
                snapshotLevelSetParticleNeighborReferences(
                    interactions.particleNeighborReferencePoses(), levelSetParticles, levelSetParticleView.size, stream);
                interactions.markParticleNeighborCacheValid();
            }
            else
            {
                clearLevelSetParticleNeighborAreas(interactions.particleNeighbors(), stream);
            }
            if (rebuildSurfaceNodeNeighbors)
            {
                interactions.invalidateSurfaceNodeNeighborCache();
                launchBuildLevelSetParticleSurfaceNodeNeighbors(
                    interactions, levelSetParticleView, geometryView, levelSetGridView.minimumBoundary,
                    domainLength, periodicAxes, surfaceNodeSkin, stream);
                snapshotLevelSetParticleNeighborReferences(
                    interactions.surfaceNodeNeighborReferencePoses(), levelSetParticles,
                    levelSetParticleView.size, stream);
                // Nodes removed by the rebuild no longer run a count thread to overwrite their old counts.
                const auto contactCounts = interactions.nodeContactRanges().device<NeighborRange::CountField>();
                if (contactCounts.size != 0)
                {
                    throwOnCudaError(cudaMemsetAsync(contactCounts.data, 0, contactCounts.size * sizeof(int), stream));
                }
                interactions.markSurfaceNodeNeighborCacheValid();
            }
            return launchDetectLevelSetParticleSurfaceNodeContacts(
                interactions, levelSetParticleView, geometryView, levelSetGridView.minimumBoundary,
                domainLength, periodicAxes, useSurfaceNodeNeighbors, stream);
        }
        catch (...)
        {
            interactions.invalidateParticleNeighborCache();
            throw;
        }
    }
} // namespace fundem
