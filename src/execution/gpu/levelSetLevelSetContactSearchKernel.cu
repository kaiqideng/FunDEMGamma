/// @file levelSetLevelSetContactSearchKernel.cu
#include "contactSearchKernel.h"

#include "contactSearchDevice.h"
#include "execution/sharedCore/levelSetParticleVerlet.h"

#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

namespace fundem
{
    namespace
    {
        constexpr int k_warpSize = 32;

        /// Counts or writes the broad-phase slave candidates for each level-set master.
        /// @param writeNeighborRows True to fill scanned ranges and initialize both candidate area sums.
        __global__ void findLevelSetParticleNeighborsKernel(
            NeighborRangeStorage::DeviceView particleNeighborRanges,
            LevelSetParticleNeighborStorage::DeviceView particleNeighbors,
            LevelSetParticleStorage::ConstDeviceView levelSetParticles,
            GeometryStorage::DeviceView geometries,
            SpatialGridStorage::SpatialGridView levelSetParticleSpatialGrid,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            Real particleVerletSkin,
            bool writeNeighborRows)
        {
            const int sortedParticleRow = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (sortedParticleRow >= static_cast<int>(levelSetParticles.size_))
            {
                return;
            }
            const int masterParticleIndex =
                levelSetParticleSpatialGrid.sortedParticles_
                    .get<SortedGridParticle::ParticleIndexField>(sortedParticleRow);
            const auto masterParticle = levelSetParticles.row(masterParticleIndex);
            const auto masterNeighborRange = particleNeighborRanges.row(masterParticleIndex);
            if (writeNeighborRows)
            {
                if (masterNeighborRange.get<NeighborRange::CountField>() == 0)
                {
                    return;
                }
            }
            else if (masterParticle.get<PointMass::InverseMassField>() == 0)
            {
                masterNeighborRange.get<NeighborRange::CountField>() = 0;
                return;
            }
            const Vec3 masterPosition = masterParticle.get<PointMass::PositionField>();
            const Real masterBoundingRadius = geometries.geometries_.get<LevelSetGeometry::BoundingRadiusField>(
                masterParticle.get<LevelSetParticle::GeometryIndexField>());
            const Real masterSearchRadius = masterBoundingRadius + particleVerletSkin;
            int masterNeighborCount = 0;
            const int firstNeighborRow = writeNeighborRows
                ? masterNeighborRange.get<NeighborRange::EndOffsetField>()
                    - masterNeighborRange.get<NeighborRange::CountField>()
                : 0;
            const int masterSpatialGridLevelIndex =
                gpuSearch::findSpatialGridLevelIndexForSortedParticleRow(
                    levelSetParticleSpatialGrid, sortedParticleRow);
            gpuSearch::visitContactCandidates(
                levelSetParticleSpatialGrid, levelSetParticles, masterPosition,
                [&](int slaveParticleIndex, const auto& slaveParticle, const Vec3& slavePosition)
                {
                    const int slaveGeometryIndex =
                        slaveParticle.template get<LevelSetParticle::GeometryIndexField>();
                    const auto slaveGeometry = geometries.geometries_.row(slaveGeometryIndex);
                    const Real slaveBoundingRadius = slaveGeometry.get<LevelSetGeometry::BoundingRadiusField>();
                    const Real slaveInverseMass = slaveParticle.template get<PointMass::InverseMassField>();
                    if (!isContactPairOwner(
                            masterParticleIndex, slaveParticleIndex, masterBoundingRadius, slaveBoundingRadius,
                            slaveInverseMass) ||
                        !hasBoundingSphereOverlap(
                            masterPosition, slavePosition, masterSearchRadius,
                            slaveGeometry.get<LevelSetGeometry::SearchBoundingRadiusField>()))
                    {
                        return;
                    }
                    const auto envelopeAxis = particleVerletSkin > 0 && slaveInverseMass == 0
                        ? slaveGeometry.get<LevelSetGeometry::VerletEnvelopeAxisField>()
                        : LevelSetVerletEnvelopeAxis::None;
                    const Quaternion slaveOrientation = slaveParticle.template get<RigidBody::OrientationField>();
                    const bool overlapsSlave = envelopeAxis != LevelSetVerletEnvelopeAxis::None
                        ? overlapsLevelSetVerletEnvelope(
                            masterPosition, slavePosition, slaveOrientation,
                            slaveGeometry.get<LevelSetGeometry::VerletEnvelopeBoundsField>(), envelopeAxis,
                            slaveGeometry.get<LevelSetGeometry::VerletEnvelopeBoundingRadiusField>(),
                            masterSearchRadius)
                        : overlapsSlaveSdfGridBounds(
                            masterPosition, slavePosition, slaveOrientation,
                            slaveGeometry.get<LevelSetGeometry::GridOriginField>(),
                            slaveGeometry.get<LevelSetGeometry::GridNodeCountsPerAxisField>(),
                            slaveGeometry.get<LevelSetGeometry::GridSpacingField>(), masterSearchRadius);
                    if (!overlapsSlave)
                    {
                        return;
                    }
                    if (writeNeighborRows)
                    {
                        const auto particleNeighbor = particleNeighbors.row(firstNeighborRow + masterNeighborCount);
                        particleNeighbor.get<LevelSetParticleNeighbor::NeighborParticleIndexField>() =
                            slaveParticleIndex;
                        particleNeighbor.get<LevelSetParticleNeighbor::TotalContactAreaField>() = 0;
                        particleNeighbor.get<LevelSetParticleNeighbor::TotalPenetratingNodeAreaField>() = 0;
                    }
                    ++masterNeighborCount;
                },
                masterSearchRadius, masterSpatialGridLevelIndex, domainLength, periodicAxes);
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
            const int historyEndOffset = contactHistoryRanges.data_[globalSurfaceNodeIndex];
            const int historyBeginOffset = globalSurfaceNodeIndex == 0 ? 0
                : contactHistoryRanges.data_[globalSurfaceNodeIndex - 1];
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
        /// @param firstContactBuffer Optional single-hit geometry, indexed by search row.
        /// @param writeContactRows False to accumulate both areas, true to fill rows and restore springs.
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
            Real* firstContactBuffer,
            Vec3 minimumBoundary,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            bool writeContactRows,
            bool assembleForcesImmediately)
        {
            const int searchNodeIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (searchNodeIndex >= searchNodeCount)
            {
                return;
            }
            const bool usesSurfaceNodeNeighbors = activeGlobalSurfaceNodeIndices != nullptr;
            const int globalSurfaceNodeIndex = usesSurfaceNodeNeighbors
                ? activeGlobalSurfaceNodeIndices[searchNodeIndex] : searchNodeIndex;
            const bool useCompactContactRanges = nodeContactRanges.size_ < globalSurfaceNodes.size_;
            const int contactRangeIndex = useCompactContactRanges ? searchNodeIndex : globalSurfaceNodeIndex;
            const auto nodeContactRange = nodeContactRanges.row(contactRangeIndex);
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
            const auto geometrySurfaceNode = geometries.surfaceNodes_.row(
                globalSurfaceNode.get<GlobalSurfaceNode::GeometrySurfaceNodeIndexField>());
            const Vec3 masterPosition = masterParticle.get<PointMass::PositionField>();
            const Vec3 surfaceNodeWorldPosition = masterPosition + rotateUnit(
                masterParticle.get<RigidBody::OrientationField>(),
                geometrySurfaceNode.get<SurfaceNode::LocalPositionField>());
            const Real surfaceNodeArea = geometrySurfaceNode.get<SurfaceNode::AreaField>();
            const int firstContactRow = writeContactRows
                ? nodeContactRange.get<NeighborRange::EndOffsetField>()
                    - nodeContactRange.get<NeighborRange::CountField>()
                : 0;
            const bool reuseFirstContact = writeContactRows && firstContactBuffer != nullptr &&
                nodeContactRange.get<NeighborRange::CountField>() == 1;
            const bool usesPeriodicBoundaries = hasPeriodicAxes(periodicAxes);
            const Vec3 foldedMasterPosition = usesPeriodicBoundaries
                ? wrapPeriodicPosition(masterPosition, minimumBoundary, domainLength, periodicAxes)
                : masterPosition;
            int nodeContactCount = 0;
            for (int candidateRow = neighborBeginOffset; candidateRow < neighborEndOffset; ++candidateRow)
            {
                Vec3 contactPoint, contactNormal;
                Real overlap;
                int particleNeighborRow;
                if (reuseFirstContact)
                {
                    particleNeighborRow = gpuSearch::loadFirstContact(
                        contactNormal, overlap, firstContactBuffer, searchNodeCount, searchNodeIndex);
                    contactPoint = surfaceNodeWorldPosition + (0.5 * overlap) * contactNormal;
                }
                else
                {
                    particleNeighborRow = usesSurfaceNodeNeighbors
                        ? surfaceNodeParticleNeighborRowIndices[candidateRow] : candidateRow;
                }
                const auto particleNeighbor = particleNeighbors.row(particleNeighborRow);
                const int slaveParticleIndex =
                    particleNeighbor.get<LevelSetParticleNeighbor::NeighborParticleIndexField>();
                const auto slaveParticle = levelSetParticles.row(slaveParticleIndex);
                if (!reuseFirstContact)
                {
                    const int slaveGeometryIndex = slaveParticle.get<LevelSetParticle::GeometryIndexField>();
                    const auto slaveGeometry = geometries.geometries_.row(slaveGeometryIndex);
                    Vec3 slavePosition = slaveParticle.get<PointMass::PositionField>();
                    if (usesPeriodicBoundaries)
                    {
                        cuda::std::array<int, 3> slaveImageIndex{};
                        slavePosition = computePeriodicSlavePosition(
                            slaveImageIndex, masterPosition, foldedMasterPosition, slavePosition,
                            minimumBoundary, domainLength, periodicAxes);
                    }
                    const Quaternion slaveOrientation = slaveParticle.get<RigidBody::OrientationField>();
                    Vec3 nearestSdfGridNodeOffset;
                    Real sdfCornerSignedDistances[8];
                    if (!gpuSearch::sampleSlaveSdfCell(
                        nearestSdfGridNodeOffset, sdfCornerSignedDistances,
                        surfaceNodeWorldPosition,
                        slavePosition, slaveOrientation,
                        geometries, slaveGeometryIndex,
                        0) ||
                        !detectLevelSetNodeContact(
                            contactPoint, contactNormal, overlap,
                            surfaceNodeWorldPosition, slaveOrientation,
                            nearestSdfGridNodeOffset, sdfCornerSignedDistances,
                            slaveGeometry.get<LevelSetGeometry::InverseGridSpacingField>()))
                    {
                        continue;
                    }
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
                        particleNeighbor.get<LevelSetParticleNeighbor::TotalPenetratingNodeAreaField>();
                    contact.get<Contact::EffectiveMassField>() = computeLevelSetNodeEffectiveMass(
                        pairEffectiveMass, penetratingNodeArea, totalPenetratingNodeArea);
                    contact.get<LevelSetContact::GlobalSurfaceNodeIndexField>() = globalSurfaceNodeIndex;
                    contact.get<LevelSetContact::AreaField>() = surfaceNodeArea;
                    if (!assembleForcesImmediately)
                    {
                        contact.get<Contact::ForceField>() = Vec3::zero();
                        contact.get<Contact::NormalForceMagnitudeField>() = 0;
                        contact.get<Contact::NormalElasticEnergyField>() = 0;
                        contact.get<LevelSetContact::TangentialElasticEnergyField>() = 0;
                    }
                    contact.get<LevelSetContact::TangentialSpringDeformationField>() =
                        findPreviousTangentialSpringDeformation(
                            contactHistoryRanges, contactHistories,
                            globalSurfaceNodeIndex, slaveParticleIndex);
                }
                else
                {
                    if (firstContactBuffer != nullptr && nodeContactCount == 0)
                    {
                        gpuSearch::saveFirstContact(
                            contactNormal, firstContactBuffer, searchNodeCount,
                            searchNodeIndex, overlap, particleNeighborRow);
                    }
                    // The count pass completes both area totals before the fill pass assigns nodal masses.
                    atomicAdd(
                        &particleNeighbor.get<LevelSetParticleNeighbor::TotalContactAreaField>(), surfaceNodeArea);
                    if (overlap > 0)
                    {
                        atomicAdd(&particleNeighbor.get<LevelSetParticleNeighbor::TotalPenetratingNodeAreaField>(),
                                  surfaceNodeArea);
                    }
                }
                if (reuseFirstContact)
                {
                    return;
                }
                ++nodeContactCount;
            }
            if (!writeContactRows)
            {
                nodeContactRange.get<NeighborRange::CountField>() = nodeContactCount;
            }
        }

        using LevelSetParticleVerletReferenceStorage = HostDeviceStorage<LevelSetParticleVerletReferencePose>;

        /// Replaces particle neighbor ranges and rows by count, scan, and fill.
        void launchBuildLevelSetParticleNeighbors(
            LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage::ConstDeviceView& levelSetParticles,
            const GeometryStorage::DeviceView& geometries,
            const SpatialGridStorage::SpatialGridView& levelSetParticleSpatialGrid,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            Real particleVerletSkin,
            cudaStream_t stream)
        {
            auto& particleNeighborRanges = interactions.particleNeighborRanges();
            const auto particleNeighborRangeView = particleNeighborRanges.device();
            const int particleCount = static_cast<int>(levelSetParticles.size_);
            if (particleCount > 0)
            {
                findLevelSetParticleNeighborsKernel<<<
                    gpuSearch::computeBlockCount(particleCount), gpuSearch::k_threadsPerBlock, 0, stream>>>(
                    particleNeighborRangeView, {}, levelSetParticles, geometries, levelSetParticleSpatialGrid,
                    domainLength, periodicAxes, particleVerletSkin, false);
                throwOnCudaError(cudaGetLastError());
            }
            NeighborRange::launchComputePrefixSumOnDevice(particleNeighborRanges, stream);
            const int neighborCount = interactions.downloadParticleNeighborCount(stream);
            interactions.particleNeighbors().resizeRowsDevice(neighborCount, stream);
            if (neighborCount > 0)
            {
                findLevelSetParticleNeighborsKernel<<<
                    gpuSearch::computeBlockCount(particleCount), gpuSearch::k_threadsPerBlock, 0, stream>>>(
                    particleNeighborRangeView, interactions.particleNeighbors().device(),
                    levelSetParticles, geometries, levelSetParticleSpatialGrid,
                    domainLength, periodicAxes, particleVerletSkin, true);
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
            const auto referenceOrientations =
                references.device<LevelSetParticleVerletReferencePose::OrientationField>();
            throwOnCudaError(cudaMemcpyAsync(
                referencePositions.data_, levelSetParticles.device<PointMass::PositionField>().data_,
                particleCount * sizeof(Vec3), cudaMemcpyDeviceToDevice, stream));
            throwOnCudaError(cudaMemcpyAsync(
                referenceOrientations.data_, levelSetParticles.device<RigidBody::OrientationField>().data_,
                particleCount * sizeof(Quaternion), cudaMemcpyDeviceToDevice, stream));
        }

        /// Tests the slave search bound, then its swept envelope or the precomputed SDF cell flags.
        __device__ bool canLevelSetParticleSurfaceNodeReachContact(
            const Vec3& surfaceNodeWorldPosition,
            const Vec3& slavePosition,
            const Quaternion& slaveOrientation,
            const GeometryStorage::DeviceView& geometries,
            int slaveGeometryIndex,
            Real surfaceNodeVerletSkin,
            bool isInfiniteMassSlave)
        {
            const auto slaveGeometry = geometries.geometries_.row(slaveGeometryIndex);
            if (!hasBoundingSphereOverlap(
                    surfaceNodeWorldPosition, slavePosition, surfaceNodeVerletSkin,
                    slaveGeometry.get<LevelSetGeometry::SearchBoundingRadiusField>()))
            {
                return false;
            }
            const auto envelopeAxis = isInfiniteMassSlave
                                          ? slaveGeometry.get<LevelSetGeometry::VerletEnvelopeAxisField>()
                                          : LevelSetVerletEnvelopeAxis::None;
            if (envelopeAxis != LevelSetVerletEnvelopeAxis::None)
            {
                // Cache every reachable part of the envelope so that a spin may expose a different active SDF cell.
                return overlapsLevelSetVerletEnvelope(
                    surfaceNodeWorldPosition, slavePosition, slaveOrientation,
                    slaveGeometry.get<LevelSetGeometry::VerletEnvelopeBoundsField>(), envelopeAxis,
                    slaveGeometry.get<LevelSetGeometry::VerletEnvelopeBoundingRadiusField>(), surfaceNodeVerletSkin);
            }
            const auto& sdfGridNodeCountsPerAxis = slaveGeometry.get<LevelSetGeometry::GridNodeCountsPerAxisField>();
            FixedArray<int, 3> minimumSdfCellCoordinates{}, maximumSdfCellCoordinates{};
            if (!computeBufferedSdfCellBounds(
                    minimumSdfCellCoordinates, maximumSdfCellCoordinates,
                    surfaceNodeWorldPosition, slavePosition, slaveOrientation,
                    slaveGeometry.get<LevelSetGeometry::GridOriginField>(), sdfGridNodeCountsPerAxis,
                    slaveGeometry.get<LevelSetGeometry::GridSpacingField>(),
                    slaveGeometry.get<LevelSetGeometry::InverseGridSpacingField>(), surfaceNodeVerletSkin))
            {
                return false;
            }

            const int sdfRowStride = sdfGridNodeCountsPerAxis[0];
            const int sdfPlaneStride = sdfRowStride * sdfGridNodeCountsPerAxis[1];
            const int signedDistanceOffset = slaveGeometry.get<LevelSetGeometry::SignedDistanceOffsetField>();
            for (int z = minimumSdfCellCoordinates[2]; z <= maximumSdfCellCoordinates[2]; ++z)
            {
                for (int y = minimumSdfCellCoordinates[1]; y <= maximumSdfCellCoordinates[1]; ++y)
                {
                    for (int x = minimumSdfCellCoordinates[0]; x <= maximumSdfCellCoordinates[0]; ++x)
                    {
                        const int firstSdfCornerRow = signedDistanceOffset + z * sdfPlaneStride + y * sdfRowStride + x;
                        if (geometries.sdfCellContactFlags_[firstSdfCornerRow] != 0)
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
            Real surfaceNodeVerletSkin)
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
            const Vec3 surfaceNodeInMasterFrame = geometries.surfaceNodes_.get<SurfaceNode::LocalPositionField>(
                globalSurfaceNode.get<GlobalSurfaceNode::GeometrySurfaceNodeIndexField>());
            const Vec3 surfaceNodeWorldPosition = masterPosition +
                rotateUnit(masterParticle.get<RigidBody::OrientationField>(), surfaceNodeInMasterFrame);
            const int firstNodeNeighborRow = writeNeighborRows
                ? surfaceNodeNeighborEndOffsets[searchNodeIndex] -
                    candidateCountsByGlobalSurfaceNode[globalSurfaceNodeIndex] : 0;
            const bool usesPeriodicBoundaries = hasPeriodicAxes(periodicAxes);
            const Vec3 foldedMasterPosition = usesPeriodicBoundaries
                ? wrapPeriodicPosition(masterPosition, minimumBoundary, domainLength, periodicAxes)
                : masterPosition;
            int nodeCandidateCount = 0;
            for (int particleNeighborRow = neighborBeginOffset;
                 particleNeighborRow < neighborEndOffset; ++particleNeighborRow)
            {
                const int slaveParticleIndex =
                    particleNeighbors.get<LevelSetParticleNeighbor::NeighborParticleIndexField>(particleNeighborRow);
                const auto slaveParticle = levelSetParticles.row(slaveParticleIndex);
                Vec3 slavePosition = slaveParticle.get<PointMass::PositionField>();
                if (usesPeriodicBoundaries)
                {
                    cuda::std::array<int, 3> slaveImageIndex{};
                    slavePosition = computePeriodicSlavePosition(
                        slaveImageIndex, masterPosition, foldedMasterPosition, slavePosition,
                        minimumBoundary, domainLength, periodicAxes);
                }
                if (canLevelSetParticleSurfaceNodeReachContact(
                        surfaceNodeWorldPosition, slavePosition, slaveParticle.get<RigidBody::OrientationField>(),
                        geometries, slaveParticle.get<LevelSetParticle::GeometryIndexField>(), surfaceNodeVerletSkin,
                        slaveParticle.get<PointMass::InverseMassField>() == 0))
                {
                    if (writeNeighborRows)
                    {
                        surfaceNodeParticleNeighborRowIndices[firstNodeNeighborRow + nodeCandidateCount] =
                            particleNeighborRow;
                    }
                    ++nodeCandidateCount;
                }
            }
            if (!writeNeighborRows)
            {
                candidateCountsByGlobalSurfaceNode[globalSurfaceNodeIndex] = nodeCandidateCount;
            }
        }

        /// Gathers candidate counts for the selected global surface-node rows.
        __global__ void gatherLevelSetParticleSurfaceNodeNeighborCountsKernel(
            int* surfaceNodeNeighborCounts,
            const int* activeGlobalSurfaceNodeIndices,
            const int* candidateCountsByGlobalSurfaceNode,
            int activeSurfaceNodeCount)
        {
            const int activeSurfaceNodeIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (activeSurfaceNodeIndex < activeSurfaceNodeCount)
            {
                surfaceNodeNeighborCounts[activeSurfaceNodeIndex] =
                    candidateCountsByGlobalSurfaceNode[activeGlobalSurfaceNodeIndices[activeSurfaceNodeIndex]];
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
            Real surfaceNodeVerletSkin,
            cudaStream_t stream)
        {
            const auto globalSurfaceNodes = interactions.globalSurfaceNodes().readOnlyDevice();
            const auto particleNeighbors = interactions.particleNeighbors().readOnlyDevice();
            auto& surfaceNodeNeighbors = interactions.surfaceNodeNeighbors();
            auto& activeGlobalSurfaceNodeIndices = surfaceNodeNeighbors.activeGlobalSurfaceNodeIndices();
            auto& surfaceNodeNeighborRanges = surfaceNodeNeighbors.nodeNeighborRanges();
            auto& surfaceNodeParticleNeighborRows = surfaceNodeNeighbors.particleNeighborRowIndices();
            const auto surfaceNodeCount = globalSurfaceNodes.size_;
            if (surfaceNodeCount == 0 || particleNeighbors.size_ == 0)
            {
                activeGlobalSurfaceNodeIndices.resizeRowsDevice(0, stream);
                surfaceNodeNeighborRanges.resizeRowsDevice(0, stream);
                surfaceNodeParticleNeighborRows.resizeRowsDevice(0, stream);
                return;
            }

            // Dense storage is limited to node counts and the temporary selection output.
            const auto nodeIndexBytes = surfaceNodeCount * sizeof(int);
            const auto countsBuffer = gpuSearch::allocateVerletSearchBufferDevice(nodeIndexBytes, stream);
            const auto selectedNodesBuffer = gpuSearch::allocateVerletSearchBufferDevice(nodeIndexBytes, stream);
            const auto selectedCountBuffer = gpuSearch::allocateVerletSearchBufferDevice(sizeof(int), stream);
            auto* candidateCountsByGlobalSurfaceNode = static_cast<int*>(countsBuffer.get());
            auto* selectedGlobalSurfaceNodeIndices = static_cast<int*>(selectedNodesBuffer.get());
            auto* selectedNodeCount = static_cast<int*>(selectedCountBuffer.get());
            const auto particleNeighborRanges = interactions.particleNeighborRanges().readOnlyDevice();
            const int denseNodeCount = static_cast<int>(surfaceNodeCount);
            buildLevelSetParticleSurfaceNodeNeighborsKernel<<<
                gpuSearch::computeBlockCount(denseNodeCount), gpuSearch::k_threadsPerBlock, 0, stream>>>(
                candidateCountsByGlobalSurfaceNode, nullptr, nullptr, nullptr,
                particleNeighborRanges, particleNeighbors, globalSurfaceNodes, levelSetParticles, geometries,
                minimumBoundary, domainLength, periodicAxes, denseNodeCount, surfaceNodeVerletSkin);
            throwOnCudaError(cudaGetLastError());

            const auto globalNodeIndices = thrust::make_counting_iterator(0);
            std::size_t workspaceBytes{};
            throwOnCudaError(cub::DeviceSelect::Flagged(
                nullptr, workspaceBytes, globalNodeIndices, candidateCountsByGlobalSurfaceNode,
                selectedGlobalSurfaceNodeIndices, selectedNodeCount, denseNodeCount, stream));
            const auto workspace = gpuSearch::allocateVerletSearchBufferDevice(workspaceBytes, stream);
            throwOnCudaError(cub::DeviceSelect::Flagged(
                workspace.get(), workspaceBytes, globalNodeIndices, candidateCountsByGlobalSurfaceNode,
                selectedGlobalSurfaceNodeIndices, selectedNodeCount, denseNodeCount, stream));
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
            const auto selectedIndices = activeGlobalSurfaceNodeIndices.device();
            throwOnCudaError(cudaMemcpyAsync(selectedIndices.data_, selectedGlobalSurfaceNodeIndices,
                selectedIndices.size_ * sizeof(int), cudaMemcpyDeviceToDevice, stream));
            gatherLevelSetParticleSurfaceNodeNeighborCountsKernel<<<
                gpuSearch::computeBlockCount(activeNodeCount), gpuSearch::k_threadsPerBlock, 0, stream>>>(
                surfaceNodeNeighborRanges.device<NeighborRange::CountField>().data_,
                selectedIndices.data_, candidateCountsByGlobalSurfaceNode, activeNodeCount);
            throwOnCudaError(cudaGetLastError());
            NeighborRange::launchComputePrefixSumOnDevice(surfaceNodeNeighborRanges, stream);

            const int candidateCount = NeighborRange::downloadTotalCount(surfaceNodeNeighborRanges, stream);
            surfaceNodeParticleNeighborRows.resizeRowsDevice(candidateCount, stream);
            buildLevelSetParticleSurfaceNodeNeighborsKernel<<<
                gpuSearch::computeBlockCount(activeNodeCount), gpuSearch::k_threadsPerBlock, 0, stream>>>(
                candidateCountsByGlobalSurfaceNode,
                surfaceNodeParticleNeighborRows.device().data_,
                selectedIndices.data_, surfaceNodeNeighborRanges.device<NeighborRange::EndOffsetField>().data_,
                particleNeighborRanges, particleNeighbors, globalSurfaceNodes, levelSetParticles, geometries,
                minimumBoundary, domainLength, periodicAxes, activeNodeCount, surfaceNodeVerletSkin);
            throwOnCudaError(cudaGetLastError());
        }

        /// Clears the new step's nodal area accumulators while keeping the cached particle pair indices.
        void clearLevelSetParticleNeighborAreas(LevelSetParticleNeighborStorage& particleNeighbors, cudaStream_t stream)
        {
            const auto totalAreas = particleNeighbors.device<LevelSetParticleNeighbor::TotalContactAreaField>();
            if (totalAreas.size_ != 0)
            {
                throwOnCudaError(cudaMemsetAsync(totalAreas.data_, 0, totalAreas.size_ * sizeof(Real), stream));
                const auto penetratingAreas =
                    particleNeighbors.device<LevelSetParticleNeighbor::TotalPenetratingNodeAreaField>();
                throwOnCudaError(cudaMemsetAsync(
                    penetratingAreas.data_, 0, penetratingAreas.size_ * sizeof(Real), stream));
            }
        }

        /// Restores the full prefix view for history, callbacks and restart after scanning only active nodes.
        /// Each warp spans the gap from an active node to its successor, striped along CUDA grid y. Interval zero
        /// covers the leading gap. Nonactive counts were zeroed when the active list changed.
        __global__ void expandNodeContactRangesKernel(
            NeighborRangeStorage::DeviceView globalRanges,
            NeighborRangeStorage::ConstDeviceView activeRanges,
            const int* activeGlobalSurfaceNodeIndices)
        {
            const std::size_t activeIntervalIndex =
                (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / k_warpSize;
            if (activeIntervalIndex > activeRanges.size_)
            {
                return;
            }
            const int lane = threadIdx.x % k_warpSize;
            const std::size_t globalNodeBegin =
                activeIntervalIndex == 0 ? 0 : activeGlobalSurfaceNodeIndices[activeIntervalIndex - 1];
            const std::size_t globalNodeEnd = activeIntervalIndex == activeRanges.size_
                ? globalRanges.size_ : activeGlobalSurfaceNodeIndices[activeIntervalIndex];
            const int endOffset =
                activeIntervalIndex == 0 ? 0 : activeRanges.get<NeighborRange::EndOffsetField>(activeIntervalIndex - 1);
            if (lane == 0 && blockIdx.y == 0 && activeIntervalIndex != 0)
            {
                globalRanges.get<NeighborRange::CountField>(globalNodeBegin) =
                    activeRanges.get<NeighborRange::CountField>(activeIntervalIndex - 1);
            }
            const auto firstGlobalNodeForLane = globalNodeBegin + blockIdx.y * k_warpSize + lane;
            for (std::size_t globalSurfaceNodeIndex = firstGlobalNodeForLane; globalSurfaceNodeIndex < globalNodeEnd;
                 globalSurfaceNodeIndex += gridDim.y * k_warpSize)
            {
                globalRanges.get<NeighborRange::EndOffsetField>(globalSurfaceNodeIndex) = endOffset;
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
            bool assembleForcesImmediately,
            cudaStream_t stream)
        {
            auto& nodeContactRanges = interactions.nodeContactRanges();
            const auto globalSurfaceNodes = interactions.globalSurfaceNodes().readOnlyDevice();
            const auto contactHistoryRanges = interactions.contactHistoryRanges().readOnlyDevice();
            const auto contactHistories = interactions.contactHistories().readOnlyDevice();
            const auto particleNeighbors = interactions.particleNeighbors().device();
            auto& surfaceNodeNeighbors = interactions.surfaceNodeNeighbors();
            const auto neighborRanges = useSurfaceNodeNeighbors
                ? surfaceNodeNeighbors.nodeNeighborRanges().readOnlyDevice()
                : interactions.particleNeighborRanges().readOnlyDevice();
            const int* activeGlobalSurfaceNodeIndices = nullptr;
            const int* surfaceNodeParticleNeighborRowIndices = nullptr;
            int searchNodeCount = static_cast<int>(globalSurfaceNodes.size_);
            if (useSurfaceNodeNeighbors)
            {
                const auto activeIndices =
                    surfaceNodeNeighbors.activeGlobalSurfaceNodeIndices().device();
                searchNodeCount = static_cast<int>(activeIndices.size_);
                activeGlobalSurfaceNodeIndices = activeIndices.data_;
                surfaceNodeParticleNeighborRowIndices =
                    surfaceNodeNeighbors.particleNeighborRowIndices().device().data_;
            }
            // A warp expands each compact interval. For closely spaced candidates a dense scan costs less.
            const bool useCompactContactRanges = useSurfaceNodeNeighbors &&
                static_cast<std::size_t>(searchNodeCount) * k_warpSize < globalSurfaceNodes.size_;
            auto& scanRanges = useCompactContactRanges ? interactions.activeNodeContactRanges() : nodeContactRanges;
            if (useCompactContactRanges)
            {
                scanRanges.resizeRowsDevice(searchNodeCount, stream);
            }
            const auto nodeContactRangeView = scanRanges.device();
            const auto firstContactBuffer = gpuSearch::allocateFirstContactBuffer(
                searchNodeCount, contactHistories.size_, stream);
            const auto launchContactPass = [&](
                const LevelSetContactStorage::DeviceView& contacts, bool writeContactRows)
            {
                detectLevelSetNodeContactsKernel<<<
                    gpuSearch::computeBlockCount(searchNodeCount), gpuSearch::k_threadsPerBlock, 0, stream>>>(
                    nodeContactRangeView, contacts, particleNeighbors, neighborRanges,
                    globalSurfaceNodes, levelSetParticles, geometries,
                    contactHistoryRanges, contactHistories,
                    activeGlobalSurfaceNodeIndices, surfaceNodeParticleNeighborRowIndices, searchNodeCount,
                    firstContactBuffer.get(), minimumBoundary, domainLength, periodicAxes,
                    writeContactRows, assembleForcesImmediately);
                throwOnCudaError(cudaGetLastError());
            };
            if (searchNodeCount > 0)
            {
                launchContactPass({}, false);
            }
            NeighborRange::launchComputePrefixSumOnDevice(scanRanges, stream);
            if (useCompactContactRanges && searchNodeCount != 0)
            {
                constexpr int k_warpsPerBlock = gpuSearch::k_threadsPerBlock / k_warpSize;
                // Split very long gaps across blocks when only a handful of nodes remain active.
                // The interval count includes the leading gap and is therefore always positive.
                constexpr int k_rowsPerStripe = 8 * k_warpSize;
                constexpr unsigned int k_maximumCudaGridY = 65535;
                const std::size_t intervalCount = searchNodeCount + 1;
                const auto stripeCount = 1 + (globalSurfaceNodes.size_ - 1) / (intervalCount * k_rowsPerStripe);
                const dim3 blocks(
                    1 + searchNodeCount / k_warpsPerBlock,
                    stripeCount < k_maximumCudaGridY ? static_cast<unsigned int>(stripeCount) : k_maximumCudaGridY);
                expandNodeContactRangesKernel<<<blocks, gpuSearch::k_threadsPerBlock, 0, stream>>>(
                    nodeContactRanges.device(), scanRanges.readOnlyDevice(), activeGlobalSurfaceNodeIndices);
                throwOnCudaError(cudaGetLastError());
            }
            const int contactCount = interactions.downloadContactCount(stream);
            if (contactCount > 0)
            {
                launchContactPass(interactions.contacts().device(), true);
            }
            return contactCount;
        }
    } // namespace

    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        cudaStream_t stream)
    {
        return launchSearchLevelSetLevelSetContacts(
            interactions, levelSetParticles, geometries, levelSetParticleSpatialGrid, {}, {}, stream);
    }

    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream)
    {
        return launchSearchLevelSetLevelSetContacts(
            interactions, levelSetParticles, geometries, levelSetParticleSpatialGrid, domainLength, periodicAxes,
            0, 0, false, stream);
    }

    int launchSearchLevelSetParticleVerletContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin,
        cudaStream_t stream)
    {
        launchCheckLevelSetParticleVerletNeighbors(
            interactions, levelSetParticles, geometries, particleVerletSkin, surfaceNodeVerletSkin, stream);
        return launchSearchLevelSetLevelSetContacts(
            interactions, levelSetParticles, geometries, levelSetParticleSpatialGrid,
            domainLength, periodicAxes, particleVerletSkin, surfaceNodeVerletSkin, false, stream);
    }

    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin,
        bool assembleForcesImmediately,
        cudaStream_t stream)
    {
        const auto levelSetParticleView = levelSetParticles.readOnlyDevice();
        const auto geometryView = geometries.device();
        const bool useSurfaceNodeNeighbors = particleVerletSkin > 0 && surfaceNodeVerletSkin > 0;
        if (particleVerletSkin == 0 && interactions.hasValidParticleNeighborCache())
        {
            interactions.invalidateParticleNeighborCache();
        }
        try
        {
            if (!interactions.hasValidParticleNeighborCache())
            {
                launchBuildLevelSetParticleNeighbors(
                    interactions, levelSetParticleView, geometryView, levelSetParticleSpatialGrid.readOnlyDevice(),
                    domainLength, periodicAxes, particleVerletSkin, stream);
                if (particleVerletSkin > 0)
                {
                    snapshotLevelSetParticleNeighborReferences(
                        interactions.particleNeighborReferencePoses(), levelSetParticles,
                        levelSetParticleView.size_, stream);
                    interactions.markParticleNeighborCacheValid();
                }
            }
            else
            {
                clearLevelSetParticleNeighborAreas(interactions.particleNeighbors(), stream);
            }
            if (useSurfaceNodeNeighbors && !interactions.hasValidSurfaceNodeNeighborCache())
            {
                launchBuildLevelSetParticleSurfaceNodeNeighbors(
                    interactions, levelSetParticleView, geometryView, levelSetParticleSpatialGrid.minimumBoundary(),
                    domainLength, periodicAxes, surfaceNodeVerletSkin, stream);
                snapshotLevelSetParticleNeighborReferences(
                    interactions.surfaceNodeNeighborReferencePoses(), levelSetParticles,
                    levelSetParticleView.size_, stream);
                // Nodes removed by the rebuild no longer run a count thread to overwrite their old counts.
                const auto contactCounts = interactions.nodeContactRanges().device<NeighborRange::CountField>();
                if (contactCounts.size_ != 0)
                {
                    throwOnCudaError(
                        cudaMemsetAsync(contactCounts.data_, 0, contactCounts.size_ * sizeof(int), stream));
                }
                const auto& activeNodes = interactions.surfaceNodeNeighbors().activeGlobalSurfaceNodeIndices();
                if (contactCounts.size_ != 0 && activeNodes.device().size_ == 0)
                {
                    // An empty active list launches no expansion. Publish its all-zero prefix only once.
                    const auto offsets = interactions.nodeContactRanges().device<NeighborRange::EndOffsetField>();
                    throwOnCudaError(cudaMemsetAsync(offsets.data_, 0, offsets.size_ * sizeof(int), stream));
                }
                interactions.markSurfaceNodeNeighborCacheValid();
            }
            return launchDetectLevelSetParticleSurfaceNodeContacts(
                interactions, levelSetParticleView, geometryView, levelSetParticleSpatialGrid.minimumBoundary(),
                domainLength, periodicAxes, useSurfaceNodeNeighbors, assembleForcesImmediately, stream);
        }
        catch (...)
        {
            interactions.invalidateParticleNeighborCache();
            throw;
        }
    }
} // namespace fundem
