/// @file levelSetLevelSetContactSearchKernel.cu
#include "contactSearchKernel.h"

#include "contactSearchDevice.h"
#include "execution/sharedCore/levelSetParticleVerlet.h"

#include <cub/block/block_scan.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>

namespace fundem
{
    namespace
    {
        constexpr int k_nodesPerContactScanBlock =
            LevelSetParticleSurfaceNodeNeighborStorage::k_nodesPerContactScanBlock;

        /// Counts or writes the broad-phase slave candidates for each level-set master.
        /// @param particleNeighbors An empty view counts neighbors. A populated view receives the scanned rows.
        __global__ void findLevelSetParticleNeighborsKernel(
            NeighborRangeStorage::DeviceView particleNeighborRanges,
            LevelSetParticleNeighborStorage::DeviceView particleNeighbors,
            LevelSetParticleStorage::ConstDeviceView levelSetParticles,
            GeometryStorage::DeviceView geometries,
            SpatialGridStorage::SpatialGridView levelSetParticleSpatialGrid,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            Real particleVerletSkin)
        {
            const bool writeNeighborRows = particleNeighbors.size_ > 0;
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
                        if (particleVerletSkin == 0)
                        {
                            // A direct query visits every active row, so it needs no separate clearing pass.
                            particleNeighbor.get<LevelSetParticleNeighbor::TotalContactAreaField>() = 0;
                            particleNeighbor.get<LevelSetParticleNeighbor::TotalPenetratingNodeAreaField>() = 0;
                        }
                    }
                    ++masterNeighborCount;
                },
                masterSearchRadius, masterSpatialGridLevelIndex, domainLength, periodicAxes);
            if (!writeNeighborRows)
            {
                masterNeighborRange.get<NeighborRange::CountField>() = masterNeighborCount;
            }
        }

        using LevelSetParticleVerletReferenceStorage = HostDeviceStorage<LevelSetParticleVerletReferencePose>;

        /// Replaces particle neighbor ranges and rows by count, scan, and fill.
        void launchBuildLevelSetParticleNeighbors(
            gpuSearch::DEMStepGraph& graph,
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
                    domainLength, periodicAxes, particleVerletSkin);
                throwOnCudaError(cudaGetLastError());
            }
            graph.launchScan(
                particleNeighborRanges, gpuSearch::SearchTable::LevelSetNeighbors,
                interactions.particleNeighbors().deviceRowCount(), stream);
            if (particleCount > 0 && interactions.particleNeighbors().deviceRowCount() > 0)
            {
                findLevelSetParticleNeighborsKernel<<<
                    gpuSearch::computeBlockCount(particleCount), gpuSearch::k_threadsPerBlock, 0, stream>>>(
                    particleNeighborRangeView, interactions.particleNeighbors().device(),
                    levelSetParticles, geometries, levelSetParticleSpatialGrid,
                    domainLength, periodicAxes, particleVerletSkin);
                throwOnCudaError(cudaGetLastError());
            }
        }

        /// Records the poses used to build a candidate layer on the device.
        void snapshotLevelSetParticleNeighborReferences(
            LevelSetParticleVerletReferenceStorage& references,
            const LevelSetParticleStorage& levelSetParticles,
            cudaStream_t stream)
        {
            const auto particleCount = levelSetParticles.deviceRowCount();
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

        /// Clears the live particle pairs only. A failed reservation leaves its old area columns untouched.
        __global__ void clearLevelSetParticleNeighborAreasKernel(
            LevelSetParticleNeighborStorage::DeviceView particleNeighbors,
            const int* neighborCount)
        {
            const auto particleNeighborRow = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const auto activeCount = static_cast<std::size_t>(*neighborCount);
            if (activeCount > particleNeighbors.size_ || particleNeighborRow >= activeCount)
            {
                return;
            }
            const auto neighbor = particleNeighbors.row(particleNeighborRow);
            neighbor.get<LevelSetParticleNeighbor::TotalContactAreaField>() = 0;
            neighbor.get<LevelSetParticleNeighbor::TotalPenetratingNodeAreaField>() = 0;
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

            const int signedDistanceOffset = slaveGeometry.get<LevelSetGeometry::SignedDistanceOffsetField>();
            return hasPotentialContactInSdfCells(
                minimumSdfCellCoordinates, maximumSdfCellCoordinates, sdfGridNodeCountsPerAxis,
                geometries.sdfCellContactFlags_ + signedDistanceOffset);
        }

        /// Counts buffered candidates or writes the compact neighbor rows in particle order.
        /// A single hit is stored as -1 - particleNeighborRow. CUB selects all nonzero entries, including row zero.
        __global__ void buildLevelSetParticleSurfaceNodeNeighborsKernel(
            int* nodeCandidateCountOrRow,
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
            Real surfaceNodeVerletSkin,
            const int* selectedNodeCount = nullptr,
            const int* missingNeighborRows = nullptr)
        {
            if (selectedNodeCount && (*selectedNodeCount > searchNodeCount || *missingNeighborRows))
            {
                return;
            }
            const int searchNodeIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (searchNodeIndex >= (selectedNodeCount ? *selectedNodeCount : searchNodeCount))
            {
                return;
            }
            const bool writeNeighborRows = activeGlobalSurfaceNodeIndices != nullptr;
            const int globalSurfaceNodeIndex = writeNeighborRows
                ? activeGlobalSurfaceNodeIndices[searchNodeIndex] : searchNodeIndex;
            const int candidateCountOrRow = writeNeighborRows ? nodeCandidateCountOrRow[globalSurfaceNodeIndex] : 0;
            if (candidateCountOrRow < 0)
            {
                const int onlyNeighborRow = surfaceNodeNeighborEndOffsets[searchNodeIndex] - 1;
                surfaceNodeParticleNeighborRowIndices[onlyNeighborRow] = -1 - candidateCountOrRow;
                return;
            }
            const auto globalSurfaceNode = globalSurfaceNodes.row(globalSurfaceNodeIndex);
            const int masterParticleIndex = globalSurfaceNode.get<GlobalSurfaceNode::OwnerParticleIndexField>();
            const auto masterNeighborRange = particleNeighborRanges.row(masterParticleIndex);
            const int masterNeighborCount = masterNeighborRange.get<NeighborRange::CountField>();
            if (masterNeighborCount == 0)
            {
                if (!writeNeighborRows)
                {
                    nodeCandidateCountOrRow[globalSurfaceNodeIndex] = 0;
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
                ? surfaceNodeNeighborEndOffsets[searchNodeIndex] - candidateCountOrRow : 0;
            const bool usesPeriodicBoundaries = hasPeriodicAxes(periodicAxes);
            const Vec3 foldedMasterPosition = usesPeriodicBoundaries
                ? wrapPeriodicPosition(masterPosition, minimumBoundary, domainLength, periodicAxes)
                : masterPosition;
            int nodeCandidateCount = 0;
            int lastCandidateRow = 0;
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
                    lastCandidateRow = particleNeighborRow;
                    ++nodeCandidateCount;
                }
            }
            if (!writeNeighborRows)
            {
                nodeCandidateCountOrRow[globalSurfaceNodeIndex] =
                    nodeCandidateCount == 1 ? -1 - lastCandidateRow : nodeCandidateCount;
            }
        }

        /// Copies only the selected node indices, decodes their counts and zero-pads the fixed graph scan.
        __global__ void gatherActiveSurfaceNodeNeighborsKernel(
            int* activeGlobalSurfaceNodeIndices,
            int* surfaceNodeNeighborCounts,
            const int* selectedGlobalSurfaceNodeIndices,
            const int* nodeCandidateCountOrRow,
            int activeNodeCapacity,
            const int* selectedNodeCount,
            int* requiredActiveRows)
        {
            const int activeNodeRow = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (activeNodeRow >= activeNodeCapacity)
            {
                return;
            }
            if (*selectedNodeCount > activeNodeCapacity || activeNodeRow >= *selectedNodeCount)
            {
                if (activeNodeRow == 0)
                {
                    *requiredActiveRows = *selectedNodeCount;
                }
                surfaceNodeNeighborCounts[activeNodeRow] = 0;
                return;
            }
            const int globalSurfaceNodeIndex = selectedGlobalSurfaceNodeIndices[activeNodeRow];
            const int candidateCountOrRow = nodeCandidateCountOrRow[globalSurfaceNodeIndex];
            activeGlobalSurfaceNodeIndices[activeNodeRow] = globalSurfaceNodeIndex;
            surfaceNodeNeighborCounts[activeNodeRow] = candidateCountOrRow < 0 ? 1 : candidateCountOrRow;
        }

        /// Builds compact node ranges and revisits particle neighbors only for nodes with multiple hits.
        void launchBuildLevelSetParticleSurfaceNodeNeighbors(
            gpuSearch::DEMStepGraph& graph,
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
            auto* selectedNodeCount = surfaceNodeNeighbors.activeNodeCount().device().data_;
            if (surfaceNodeCount == 0 || particleNeighbors.size_ == 0)
            {
                throwOnCudaError(cudaMemsetAsync(selectedNodeCount, 0, sizeof(int), stream));
                return;
            }

            // History has its own offsets. Borrow both current range columns until the node list is stored.
            // Rebuild clears every count, then the contact scan or expansion replaces every end offset.
            auto& nodeContactRanges = interactions.nodeContactRanges();
            auto* nodeCandidateCountOrRow = nodeContactRanges.device<NeighborRange::CountField>().data_;
            auto* selectedGlobalSurfaceNodeIndices = nodeContactRanges.device<NeighborRange::EndOffsetField>().data_;
            const auto particleNeighborRanges = interactions.particleNeighborRanges().readOnlyDevice();
            const int denseNodeCount = static_cast<int>(surfaceNodeCount);
            buildLevelSetParticleSurfaceNodeNeighborsKernel<<<
                gpuSearch::computeBlockCount(denseNodeCount), gpuSearch::k_threadsPerBlock, 0, stream>>>(
                nodeCandidateCountOrRow, nullptr, nullptr, nullptr,
                particleNeighborRanges, particleNeighbors, globalSurfaceNodes, levelSetParticles, geometries,
                minimumBoundary, domainLength, periodicAxes, denseNodeCount, surfaceNodeVerletSkin);
            throwOnCudaError(cudaGetLastError());

            const auto globalNodeIndices = thrust::make_counting_iterator(0);
            auto workspaceBytes = gpuSearch::surfaceNodeSelectionWorkspaceBytes(surfaceNodeCount, stream);
            void* workspace = graph.scanWorkspace(workspaceBytes);
            throwOnCudaError(cub::DeviceSelect::Flagged(
                workspace, workspaceBytes, globalNodeIndices, nodeCandidateCountOrRow,
                selectedGlobalSurfaceNodeIndices, selectedNodeCount, denseNodeCount, stream));
            // The fixed scan capacity is padded with zeros on replay.
            const int activeNodeCapacity = static_cast<int>(activeGlobalSurfaceNodeIndices.deviceRowCount());
            const auto activeIndices = activeGlobalSurfaceNodeIndices.device();
            gatherActiveSurfaceNodeNeighborsKernel<<<
                gpuSearch::computeBlockCount(activeNodeCapacity), gpuSearch::k_threadsPerBlock, 0, stream>>>(
                activeIndices.data_, surfaceNodeNeighborRanges.device<NeighborRange::CountField>().data_,
                selectedGlobalSurfaceNodeIndices, nodeCandidateCountOrRow, activeNodeCapacity, selectedNodeCount,
                graph.request(gpuSearch::SearchTable::ActiveNodes));
            throwOnCudaError(cudaGetLastError());
            graph.launchScan(
                surfaceNodeNeighborRanges, gpuSearch::SearchTable::NodeNeighbors,
                surfaceNodeParticleNeighborRows.deviceRowCount(), stream);
            buildLevelSetParticleSurfaceNodeNeighborsKernel<<<
                gpuSearch::computeBlockCount(activeNodeCapacity), gpuSearch::k_threadsPerBlock, 0, stream>>>(
                nodeCandidateCountOrRow,
                surfaceNodeParticleNeighborRows.device().data_,
                activeIndices.data_, surfaceNodeNeighborRanges.device<NeighborRange::EndOffsetField>().data_,
                particleNeighborRanges, particleNeighbors, globalSurfaceNodes, levelSetParticles, geometries,
                minimumBoundary, domainLength, periodicAxes, activeNodeCapacity, surfaceNodeVerletSkin,
                selectedNodeCount, graph.request(gpuSearch::SearchTable::NodeNeighbors));
            throwOnCudaError(cudaGetLastError());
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
        /// @param levelSetHitCache Optional single-hit geometry, indexed by search row.
        /// @param contacts An empty view accumulates both areas. A populated view receives rows and springs.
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
            Real* levelSetHitCache,
            Vec3 minimumBoundary,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            bool assembleForcesImmediately,
            const int* activeNodeCount,
            int* blockContactCounts)
        {
            const int searchNodeIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (searchNodeIndex >= searchNodeCount ||
                (activeNodeCount && (*activeNodeCount > searchNodeCount || searchNodeIndex >= *activeNodeCount)))
            {
                return;
            }
            const bool writeContactRows = contacts.size_ > 0;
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
            const bool reuseNodeContact = writeContactRows && levelSetHitCache != nullptr &&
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
                if (reuseNodeContact)
                {
                    particleNeighborRow = gpuSearch::loadLevelSetHit(
                        contactNormal, overlap, levelSetHitCache, searchNodeCount, searchNodeIndex);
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
                if (!reuseNodeContact)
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
                    if (levelSetHitCache != nullptr && nodeContactCount == 0)
                    {
                        gpuSearch::saveLevelSetHit(
                            contactNormal, levelSetHitCache, searchNodeCount,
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
                if (reuseNodeContact)
                {
                    return;
                }
                ++nodeContactCount;
            }
            if (!writeContactRows)
            {
                nodeContactRange.get<NeighborRange::CountField>() = nodeContactCount;
                if (blockContactCounts && nodeContactCount > 0)
                {
                    // Every contact has a buffered candidate. Its scan has already bounded their sum by INT_MAX.
                    const auto scanBlock = globalSurfaceNodeIndex / k_nodesPerContactScanBlock;
                    atomicAdd(blockContactCounts + scanBlock, nodeContactCount);
                }
            }
        }

        /// Expands the scanned contact totals in contiguous global node order. Empty blocks broadcast one
        /// offset without reading node counts. Only blocks with live contacts perform a local prefix scan.
        __global__ void expandNodeContactRangesKernel(
            NeighborRangeStorage::DeviceView globalRanges,
            const int* blockEndOffsets,
            const int* missingContactRows)
        {
            const auto globalNode = static_cast<std::size_t>(blockIdx.x) * k_nodesPerContactScanBlock + threadIdx.x;
            const bool validNode = globalNode < globalRanges.size_;
            if (*missingContactRows)
            {
                // Suppress the fill until the host has grown the reservation.
                if (validNode)
                {
                    globalRanges.get<NeighborRange::CountField>(globalNode) = 0;
                    globalRanges.get<NeighborRange::EndOffsetField>(globalNode) = 0;
                }
                return;
            }
            const int precedingCount = blockIdx.x == 0 ? 0 : blockEndOffsets[blockIdx.x - 1];
            int localEndOffset = 0;
            if (blockEndOffsets[blockIdx.x] != precedingCount)
            {
                const int count = validNode ? globalRanges.get<NeighborRange::CountField>(globalNode) : 0;
                using BlockScan = cub::BlockScan<int, k_nodesPerContactScanBlock>;
                __shared__ BlockScan::TempStorage workspace;
                BlockScan(workspace).InclusiveSum(count, localEndOffset);
            }
            if (validNode)
            {
                globalRanges.get<NeighborRange::EndOffsetField>(globalNode) = precedingCount + localEndOffset;
            }
        }

        /// Produces current contacts from dense body-pair ranges or compact surface-node ranges.
        void launchDetectLevelSetParticleSurfaceNodeContacts(
            gpuSearch::DEMStepGraph& graph,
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
            const auto nodeContactRangeView = nodeContactRanges.device();
            auto* levelSetHitCache = gpuSearch::levelSetContactHitCache(
                graph, searchNodeCount, contactHistories.size_, 1);
            const int* activeNodeCount = useSurfaceNodeNeighbors
                ? surfaceNodeNeighbors.activeNodeCount().device().data_ : nullptr;
            auto& blockRanges = interactions.activeNodeContactBlockRanges();
            int* blockContactCounts = nullptr;
            if (useSurfaceNodeNeighbors && searchNodeCount > 0)
            {
                const auto counts = blockRanges.device<NeighborRange::CountField>();
                blockContactCounts = counts.data_;
                throwOnCudaError(cudaMemsetAsync(blockContactCounts, 0, counts.size_ * sizeof(int), stream));
            }
            const auto launchContactPass = [&](const LevelSetContactStorage::DeviceView& contacts)
            {
                detectLevelSetNodeContactsKernel<<<
                    gpuSearch::computeBlockCount(searchNodeCount), gpuSearch::k_threadsPerBlock, 0, stream>>>(
                    nodeContactRangeView, contacts, particleNeighbors, neighborRanges,
                    globalSurfaceNodes, levelSetParticles, geometries,
                    contactHistoryRanges, contactHistories,
                    activeGlobalSurfaceNodeIndices, surfaceNodeParticleNeighborRowIndices, searchNodeCount,
                    levelSetHitCache, minimumBoundary, domainLength, periodicAxes,
                    assembleForcesImmediately, activeNodeCount, blockContactCounts);
                throwOnCudaError(cudaGetLastError());
            };
            if (searchNodeCount == 0)
            {
                return;
            }
            launchContactPass({});
            const auto contactCapacity = interactions.contacts().deviceRowCount();
            if (useSurfaceNodeNeighbors)
            {
                graph.launchScan(blockRanges, gpuSearch::SearchTable::NodeContacts, contactCapacity, stream);
                const auto blockCount = static_cast<unsigned>(blockRanges.deviceRowCount());
                expandNodeContactRangesKernel<<<blockCount, k_nodesPerContactScanBlock, 0, stream>>>(
                    nodeContactRangeView, blockRanges.device<NeighborRange::EndOffsetField>().data_,
                    graph.request(gpuSearch::SearchTable::NodeContacts));
                throwOnCudaError(cudaGetLastError());
            }
            else
            {
                graph.launchScan(nodeContactRanges, gpuSearch::SearchTable::NodeContacts, contactCapacity, stream);
            }
            if (contactCapacity > 0)
            {
                launchContactPass(interactions.contacts().device());
            }
        }

        /// Records particle and node candidates followed by exact contacts in the same graph.
        void launchLevelSetLevelSetContactPasses(
            gpuSearch::DEMStepGraph& graph,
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
            if (!interactions.hasValidParticleNeighborCache())
            {
                const auto rebuildParticles = [&](cudaStream_t rebuildStream)
                {
                    launchBuildLevelSetParticleNeighbors(
                        graph, interactions, levelSetParticleView, geometryView,
                        levelSetParticleSpatialGrid.readOnlyDevice(), domainLength, periodicAxes,
                        particleVerletSkin, rebuildStream);
                    if (particleVerletSkin > 0)
                    {
                        snapshotLevelSetParticleNeighborReferences(
                            interactions.particleNeighborReferencePoses(), levelSetParticles, rebuildStream);
                    }
                };
                graph.recordRebuild(rebuildParticles, gpuSearch::Rebuild::LevelSetPairs, stream);
            }
            if (particleVerletSkin > 0)
            {
                // A cached particle pair can survive several changes to its contacting nodes.
                const auto neighbors = interactions.particleNeighbors().device();
                const auto endOffsets = interactions.particleNeighborRanges().device<NeighborRange::EndOffsetField>();
                if (neighbors.size_ > 0 && endOffsets.size_ > 0)
                {
                    const auto blocks = gpuSearch::computeBlockCount(static_cast<int>(neighbors.size_));
                    clearLevelSetParticleNeighborAreasKernel<<<blocks, gpuSearch::k_threadsPerBlock, 0, stream>>>(
                        neighbors, endOffsets.data_ + endOffsets.size_ - 1);
                    throwOnCudaError(cudaGetLastError());
                }
            }
            if (useSurfaceNodeNeighbors && !interactions.hasValidSurfaceNodeNeighborCache())
            {
                const auto rebuildNodes = [&](cudaStream_t rebuildStream)
                {
                    launchBuildLevelSetParticleSurfaceNodeNeighbors(
                        graph, interactions, levelSetParticleView, geometryView,
                        levelSetParticleSpatialGrid.minimumBoundary(), domainLength, periodicAxes,
                        surfaceNodeVerletSkin, rebuildStream);
                    snapshotLevelSetParticleNeighborReferences(
                        interactions.surfaceNodeNeighborReferencePoses(), levelSetParticles, rebuildStream);

                    // Only active nodes receive new counts. Clear the global table when the list changes.
                    const auto counts = interactions.nodeContactRanges().device<NeighborRange::CountField>();
                    if (counts.size_ > 0)
                    {
                        throwOnCudaError(cudaMemsetAsync(counts.data_, 0, counts.size_ * sizeof(int), rebuildStream));
                    }
                };
                graph.recordRebuild(rebuildNodes, gpuSearch::Rebuild::SurfaceNodes, stream);
            }
            launchDetectLevelSetParticleSurfaceNodeContacts(
                graph, interactions, levelSetParticleView, geometryView, levelSetParticleSpatialGrid.minimumBoundary(),
                domainLength, periodicAxes, useSurfaceNodeNeighbors, assembleForcesImmediately, stream);
        }
    } // namespace

    std::size_t gpuSearch::surfaceNodeSelectionWorkspaceBytes(std::size_t globalNodeCount, cudaStream_t stream)
    {
        std::size_t workspaceBytes{};
        int* unused = nullptr;
        throwOnCudaError(cub::DeviceSelect::Flagged(
            nullptr, workspaceBytes, thrust::make_counting_iterator(0), unused, unused, unused,
            static_cast<int>(globalNodeCount), stream));
        return workspaceBytes;
    }

    void launchSearchLevelSetLevelSetContacts(
        gpuSearch::DEMStepGraph& graph,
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
        launchLevelSetLevelSetContactPasses(
            graph, interactions, levelSetParticles, geometries, levelSetParticleSpatialGrid, domainLength, periodicAxes,
            particleVerletSkin, surfaceNodeVerletSkin, true, stream);
    }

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
        return launchSearchLevelSetParticleVerletContacts(
            interactions, levelSetParticles, geometries, levelSetParticleSpatialGrid,
            domainLength, periodicAxes, 0, 0, stream);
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
        using gpuSearch::SearchTable;
        const std::size_t particleCount = levelSetParticles.size();
        if (particleCount == 0)
        {
            return 0;
        }

        // A standalone query retains its candidate tables between calls, even when the graph is recaptured.
        auto& nodeNeighbors = interactions.surfaceNodeNeighbors();
        const bool useSurfaceNodeNeighbors = particleVerletSkin > 0 && surfaceNodeVerletSkin > 0;
        if (particleVerletSkin > 0)
        {
            launchCheckLevelSetParticleVerletNeighbors(
                interactions, levelSetParticles, geometries, particleVerletSkin, surfaceNodeVerletSkin, stream);
            interactions.particleNeighborReferencePoses().resizeRowsDevice(particleCount, stream);
        }
        else
        {
            interactions.invalidateParticleNeighborCache();
        }

        const auto nodeCount = interactions.globalSurfaceNodes().deviceRowCount();
        auto& activeNodes = nodeNeighbors.activeGlobalSurfaceNodeIndices();
        if (useSurfaceNodeNeighbors)
        {
            interactions.surfaceNodeNeighborReferencePoses().resizeRowsDevice(particleCount, stream);
            nodeNeighbors.activeNodeCount().ensureRowsDevice(1, stream);
            activeNodes.ensureRowsDevice(std::min(nodeCount, particleCount), stream);
            nodeNeighbors.particleNeighborRowIndices().ensureRowsDevice(std::min(nodeCount, particleCount), stream);
        }

        while (true)
        {
            if (useSurfaceNodeNeighbors)
            {
                const auto activeCapacity = std::min(nodeCount, activeNodes.deviceRowCount());
                activeNodes.resizeRowsDevice(activeCapacity, stream);
                nodeNeighbors.nodeNeighborRanges().resizeRowsDevice(activeCapacity, stream);
                interactions.activeNodeContactBlockRanges().resizeRowsDevice(
                    nodeNeighbors.contactScanBlockCount(nodeCount), stream);
            }

            gpuSearch::DEMStepGraph graph(false);
            const auto recordSearch = [&](cudaStream_t searchStream)
            {
                launchLevelSetLevelSetContactPasses(
                    graph, interactions, levelSetParticles, geometries, levelSetParticleSpatialGrid,
                    domainLength, periodicAxes, particleVerletSkin, surfaceNodeVerletSkin, false, searchStream);
            };
            gpuSearch::reserveLevelSetSearchScratch(graph, interactions, useSurfaceNodeNeighbors, stream);
            graph.launchSearch(recordSearch, stream);
            if (graph.finishSearch(stream))
            {
                if (particleVerletSkin > 0 && !interactions.hasValidParticleNeighborCache())
                {
                    interactions.markParticleNeighborCacheValid();
                }
                if (useSurfaceNodeNeighbors)
                {
                    interactions.markSurfaceNodeNeighborCacheValid();
                }
                return graph.contactCount();
            }

            interactions.particleNeighbors().ensureRowsDevice(
                graph.requiredRows(SearchTable::LevelSetNeighbors), stream);
            if (useSurfaceNodeNeighbors)
            {
                activeNodes.ensureRowsDevice(graph.requiredRows(SearchTable::ActiveNodes), stream);
                nodeNeighbors.particleNeighborRowIndices().ensureRowsDevice(
                    graph.requiredRows(SearchTable::NodeNeighbors), stream);
            }
            interactions.contacts().ensureRowsDevice(graph.requiredRows(SearchTable::NodeContacts), stream);
        }
    }
} // namespace fundem
