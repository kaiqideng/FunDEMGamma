/// @file contactSearchKernel.cu
#include "contactSearchKernel.h"

#include "execution/sharedCore/contactDetection.h"
#include "execution/sharedCore/periodicBoundary.h"
#include "execution/sharedCore/periodicGridSearch.h"
#include "math/Indexing.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>

namespace fundem
{
    namespace
    {
        constexpr int k_threadsPerBlock = 128;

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
        /// @return True when a cell is found. Both outputs remain unchanged on a miss.
        __device__ bool sampleSlaveLevelSetCell(
            Vec3& cellFraction,
            Real (&cornerSignedDistances)[8],
            const Vec3& queryWorldPosition,
            const Vec3& slavePosition,
            const Quaternion& slaveOrientation,
            const GeometryStorage::DeviceView& geometries,
            int slaveGeometryIndex,
            Real queryRadius)
        {
            const auto slaveGeometry = geometries.geometries.row(slaveGeometryIndex);
            int cornerNodeIndices[8];
            if (!findLevelSetContactCell(
                cornerNodeIndices, cellFraction,
                queryWorldPosition,
                slavePosition, slaveOrientation,
                slaveGeometry.get<LevelSetGeometry::GridOriginField>(),
                slaveGeometry.get<LevelSetGeometry::GridNodeCountsPerAxisField>(),
                slaveGeometry.get<LevelSetGeometry::GridSpacingField>(),
                slaveGeometry.get<LevelSetGeometry::InverseGridSpacingField>(),
                queryRadius, slaveGeometry.get<LevelSetGeometry::SearchBoundingRadiusField>()))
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

        /// Counts or writes the contacts owned by each master sphere using its current grid mapping.
        /// @param writeContactRows False for counting, true for filling previously scanned owner ranges.
        __global__ void searchSphereSphereContactsKernel(
            NeighborRangeStorage::DeviceView contactRanges,
            SphereRelatedContactStorage::DeviceView contacts,
            ContactHistoryRangeStorage::ConstDeviceView contactHistoryRanges,
            SphereRelatedContactHistoryStorage::ConstDeviceView contactHistories,
            SphereStorage::ConstDeviceView spheres,
            SpatialGridStorage::SpatialGridView sphereGrid,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            bool writeContactRows)
        {
            const int sortedParticleRow = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (sortedParticleRow >= static_cast<int>(spheres.size))
            {
                return;
            }
            const int masterParticleIndex =
                sphereGrid.sortedParticles.get<SortedGridParticle::ParticleIndexField>(sortedParticleRow);
            const auto masterSphere = spheres.row(masterParticleIndex);
            const Real masterInverseMass = masterSphere.get<PointMass::InverseMassField>();
            if (masterInverseMass == 0)
            {
                if (!writeContactRows)
                {
                    contactRanges.get<NeighborRange::CountField>(masterParticleIndex) = 0;
                }
                return;
            }
            const int masterGridLevelIndex = findParticleSearchGridLevel(sphereGrid, sortedParticleRow);
            const Vec3 masterPosition = masterSphere.get<PointMass::PositionField>();
            const Real masterRadius = masterSphere.get<Sphere::RadiusField>();
            int nextContactRow = writeContactRows
                ? contactRanges.get<NeighborRange::EndOffsetField>(masterParticleIndex)
                    - contactRanges.get<NeighborRange::CountField>(masterParticleIndex)
                : 0;
            visitContactCandidates(
                sphereGrid, spheres, masterPosition,
                [&](int slaveParticleIndex, const auto& slaveSphere, const Vec3& slavePosition)
                {
                    const Real slaveInverseMass = slaveSphere.template get<PointMass::InverseMassField>();
                    const Real slaveRadius = slaveSphere.template get<Sphere::RadiusField>();
                    if (!isContactPairOwner(
                        masterParticleIndex, slaveParticleIndex,
                        masterRadius, slaveRadius,
                        slaveInverseMass))
                    {
                        return;
                    }
                    Vec3 contactPoint, contactNormal;
                    Real overlap, effectiveRadius;
                    if (detectSphereSphereContact(
                        contactPoint, contactNormal, overlap, effectiveRadius,
                        masterPosition, slavePosition,
                        masterRadius, slaveRadius))
                    {
                        if (writeContactRows)
                        {
                            writeSphereRelatedContact(
                                contactHistoryRanges, contactHistories,
                                contactPoint, contactNormal,
                                contacts, nextContactRow,
                                masterParticleIndex, slaveParticleIndex,
                                overlap, effectiveRadius,
                                computeEffectiveMass(masterInverseMass, slaveInverseMass));
                        }
                        ++nextContactRow;
                    }
                },
                masterRadius, masterGridLevelIndex, domainLength, periodicAxes);
            if (!writeContactRows)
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
            const auto masterSphere = spheres.row(masterParticleIndex);
            const Vec3 masterPosition = masterSphere.get<PointMass::PositionField>();
            const Real masterRadius = masterSphere.get<Sphere::RadiusField>();
            const Real masterInverseMass = masterSphere.get<PointMass::InverseMassField>();
            int nextContactRow = writeContactRows
                ? contactRanges.get<NeighborRange::EndOffsetField>(masterParticleIndex)
                    - contactRanges.get<NeighborRange::CountField>(masterParticleIndex)
                : 0;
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
                        masterRadius))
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
            interactions.contactHistories().ensureDeviceRows(0, stream);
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
        const auto sphereView = spheres.readOnlyDevice();
        const auto sphereGridView = sphereGrid.readOnlyDevice();
        const auto launchContactPass = [&](
            const NeighborRangeStorage::DeviceView& contactRanges,
            const SphereRelatedContactStorage::DeviceView& contacts,
            const ContactHistoryRangeStorage::ConstDeviceView& contactHistoryRanges,
            const SphereRelatedContactHistoryStorage::ConstDeviceView& contactHistories,
            bool writeContactRows)
        {
            const int sphereBlockCount = computeBlockCount(static_cast<int>(sphereView.size));
            searchSphereSphereContactsKernel<<<sphereBlockCount, k_threadsPerBlock, 0, stream>>>(
                contactRanges, contacts,
                contactHistoryRanges, contactHistories,
                sphereView, sphereGridView,
                domainLength, periodicAxes, writeContactRows);
        };
        return launchCountAndFillSphereContacts(interactions, std::cref(launchContactPass), stream);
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
                    if (!isLevelSetParticleNeighbor(
                        masterPosition, slavePosition,
                        masterParticleIndex, slaveParticleIndex,
                        masterBoundingRadius, slaveBoundingRadius,
                        slaveGeometry.get<LevelSetGeometry::SearchBoundingRadiusField>(),
                        slaveParticle.template get<PointMass::InverseMassField>()))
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
                masterBoundingRadius, masterGridLevelIndex, domainLength, periodicAxes);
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
            Vec3 minimumBoundary,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            bool writeContactRows)
        {
            const int globalSurfaceNodeIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (globalSurfaceNodeIndex >= globalSurfaceNodes.size)
            {
                return;
            }
            const auto globalSurfaceNode = globalSurfaceNodes.row(globalSurfaceNodeIndex);
            const int masterParticleIndex = globalSurfaceNode.get<GlobalSurfaceNode::OwnerParticleIndexField>();
            const auto masterNeighborRange = particleNeighborRanges.row(masterParticleIndex);
            const int neighborEndOffset = masterNeighborRange.get<NeighborRange::EndOffsetField>();
            const int neighborBeginOffset = neighborEndOffset - masterNeighborRange.get<NeighborRange::CountField>();
            const auto nodeContactRange = nodeContactRanges.row(globalSurfaceNodeIndex);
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
            for (int neighborRow = neighborBeginOffset; neighborRow < neighborEndOffset; ++neighborRow)
            {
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
    } // namespace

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
        auto& particleNeighborRanges = interactions.particleNeighborRanges();
        auto& nodeContactRanges = interactions.nodeContactRanges();
        const auto levelSetParticleView = levelSetParticles.readOnlyDevice();
        const auto levelSetGridView = levelSetGrid.readOnlyDevice();
        const auto geometryView = geometries.device();
        const auto particleNeighborRangeView = particleNeighborRanges.device();
        const auto nodeContactRangeView = nodeContactRanges.device();
        const auto globalSurfaceNodes = interactions.globalSurfaceNodes().readOnlyDevice();
        const auto contactHistoryRanges = interactions.contactHistoryRanges().readOnlyDevice();

        const int particleCount = static_cast<int>(levelSetParticleView.size);
        if (particleCount > 0)
        {
            findLevelSetParticleNeighborsKernel<<<computeBlockCount(particleCount), k_threadsPerBlock, 0, stream>>>(
                particleNeighborRangeView, {},
                levelSetParticleView, geometryView, levelSetGridView,
                domainLength, periodicAxes, false);
        }
        NeighborRange::launchComputePrefixSumOnDevice(particleNeighborRanges, stream);
        const int totalNeighborCount = interactions.downloadParticleNeighborCount(stream);
        interactions.particleNeighbors().resizeDeviceRows(totalNeighborCount, stream);
        const auto particleNeighbors = interactions.particleNeighbors().device();
        if (totalNeighborCount > 0)
        {
            findLevelSetParticleNeighborsKernel<<<computeBlockCount(particleCount), k_threadsPerBlock, 0, stream>>>(
                particleNeighborRangeView, particleNeighbors,
                levelSetParticleView, geometryView, levelSetGridView,
                domainLength, periodicAxes, true);
        }

        interactions.contactHistories().ensureDeviceRows(0, stream);
        const auto contactHistories = interactions.contactHistories().readOnlyDevice();
        const auto readOnlyParticleNeighborRanges = particleNeighborRanges.readOnlyDevice();
        const int surfaceNodeCount = static_cast<int>(globalSurfaceNodes.size);
        if (surfaceNodeCount > 0)
        {
            detectLevelSetNodeContactsKernel<<<computeBlockCount(surfaceNodeCount), k_threadsPerBlock, 0, stream>>>(
                nodeContactRangeView, {},
                particleNeighbors, readOnlyParticleNeighborRanges,
                globalSurfaceNodes, levelSetParticleView, geometryView,
                contactHistoryRanges, contactHistories,
                levelSetGridView.minimumBoundary, domainLength, periodicAxes, false);
        }
        NeighborRange::launchComputePrefixSumOnDevice(nodeContactRanges, stream);
        const int totalContactCount = interactions.downloadContactCount(stream);
        if (totalContactCount > 0)
        {
            detectLevelSetNodeContactsKernel<<<computeBlockCount(surfaceNodeCount), k_threadsPerBlock, 0, stream>>>(
                nodeContactRangeView, interactions.contacts().device(),
                particleNeighbors, readOnlyParticleNeighborRanges,
                globalSurfaceNodes, levelSetParticleView, geometryView,
                contactHistoryRanges, contactHistories,
                levelSetGridView.minimumBoundary, domainLength, periodicAxes, true);
        }
        return totalContactCount;
    }
} // namespace fundem
