/// @file sphereSphereContactSearchKernel.cu
#include "contactSearchKernel.h"

#include "contactSearchDevice.h"
#include "execution/gpu/updateParticleGridCellMappingKernel.h"

#include <algorithm>

namespace fundem
{
    namespace
    {
        // One plane per contact preserves candidate order and coalesces writes by sorted sphere row.
        using gpuSearch::k_maxCachedSlavesPerSphere;

        /// Counts or writes one owner's sphere contacts from current spatial cells or buffered candidates.
        /// @tparam t_writeContactRows True to fill previously scanned owner ranges.
        template <bool t_writeContactRows>
        __global__ void searchSphereSphereContactsKernel(
            NeighborRangeStorage::DeviceView contactRanges,
            SphereRelatedContactStorage::DeviceView contacts,
            ContactHistoryRangeStorage::ConstDeviceView contactHistoryRanges,
            SphereRelatedContactHistoryStorage::ConstDeviceView contactHistories,
            NeighborRangeStorage::ConstDeviceView neighborRanges,
            const int* const* slaveParticleIndices,
            SphereStorage::ConstDeviceView spheres,
            SpatialGridStorage::SpatialGridView sphereSpatialGrid,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            int* cachedSlaveIndices,
            bool assembleForcesImmediately)
        {
            const int sortedParticleRow = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (sortedParticleRow >= static_cast<int>(spheres.size_))
            {
                return;
            }
            const int masterParticleIndex =
                sphereSpatialGrid.sortedParticles_.get<SortedGridParticle::ParticleIndexField>(sortedParticleRow);
            int firstContactRow = 0;
            int contactCount = 0;
            int cachedContactCount = 0;
            if constexpr (t_writeContactRows)
            {
                const int ownerContactCount = contactRanges.get<NeighborRange::CountField>(masterParticleIndex);
                if (ownerContactCount == 0)
                {
                    return;
                }
                if (cachedSlaveIndices && ownerContactCount <= k_maxCachedSlavesPerSphere)
                {
                    cachedContactCount = ownerContactCount;
                }
                firstContactRow =
                    contactRanges.get<NeighborRange::EndOffsetField>(masterParticleIndex) - ownerContactCount;
            }
            const auto masterSphere = spheres.row(masterParticleIndex);
            const Real masterInverseMass = masterSphere.get<PointMass::InverseMassField>();
            if constexpr (!t_writeContactRows)
            {
                if (masterInverseMass == 0)
                {
                    contactRanges.get<NeighborRange::CountField>(masterParticleIndex) = 0;
                    return;
                }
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
                        gpuSearch::writeSphereRelatedContact(
                            contactHistoryRanges, contactHistories,
                            contactPoint, contactNormal,
                            contacts, firstContactRow + contactCount,
                            masterParticleIndex, slaveParticleIndex,
                            overlap, effectiveRadius, computeEffectiveMass(masterInverseMass, slaveInverseMass),
                            assembleForcesImmediately);
                        ++contactCount;
                    }
                }
                else
                {
                    const Real radiusSum = masterRadius + slaveRadius;
                    if (hasSphereSphereContact(distanceSquared(masterPosition, slavePosition), radiusSum * radiusSum))
                    {
                        if (cachedSlaveIndices && contactCount < k_maxCachedSlavesPerSphere)
                        {
                            cachedSlaveIndices[contactCount * spheres.size_ + sortedParticleRow] = slaveParticleIndex;
                        }
                        ++contactCount;
                    }
                }
            };
            // A cache miss or overflow repeats the original spatial query for this owner only.
            if (neighborRanges.size_ == 0 && cachedContactCount == 0)
            {
                const int masterSpatialGridLevelIndex =
                    gpuSearch::findSpatialGridLevelIndexForSortedParticleRow(sphereSpatialGrid, sortedParticleRow);
                gpuSearch::visitContactCandidates(
                    sphereSpatialGrid, spheres, masterPosition,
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
                    masterRadius, masterSpatialGridLevelIndex, domainLength, periodicAxes);
            }
            else
            {
                int beginOffset = 0;
                int endOffset = cachedContactCount;
                if (cachedContactCount == 0)
                {
                    const auto neighborRange = neighborRanges.row(masterParticleIndex);
                    endOffset = neighborRange.get<NeighborRange::EndOffsetField>();
                    beginOffset = endOffset - neighborRange.get<NeighborRange::CountField>();
                }
                const bool isPeriodic = hasPeriodicAxes(periodicAxes);
                const Vec3 foldedMasterPosition = isPeriodic
                    ? wrapPeriodicPosition(
                        masterPosition, sphereSpatialGrid.minimumBoundary_, domainLength, periodicAxes)
                    : masterPosition;
                for (int neighborRow = beginOffset; neighborRow < endOffset; ++neighborRow)
                {
                    const int slaveParticleIndex = cachedContactCount
                        ? cachedSlaveIndices[neighborRow * spheres.size_ + sortedParticleRow]
                        : (*slaveParticleIndices)[neighborRow];
                    const auto slaveSphere = spheres.row(slaveParticleIndex);
                    Vec3 slavePosition = slaveSphere.get<PointMass::PositionField>();
                    if (isPeriodic)
                    {
                        cuda::std::array<int, 3> slaveImageIndex{};
                        slavePosition = computePeriodicSlavePosition(
                            slaveImageIndex, masterPosition, foldedMasterPosition, slavePosition,
                            sphereSpatialGrid.minimumBoundary_, domainLength, periodicAxes);
                    }
                    const Real slaveRadius = slaveSphere.get<Sphere::RadiusField>();
                    visitSpherePair(slaveSphere, slavePosition, slaveParticleIndex, slaveRadius);
                }
            }
            if constexpr (!t_writeContactRows)
            {
                contactRanges.get<NeighborRange::CountField>(masterParticleIndex) = contactCount;
            }
        }

        /// Counts and fills current sphere contacts using the selected candidate source.
        void launchDetectSphereSphereContacts(
            gpuSearch::DEMStepGraph& graph,
            SphereRelatedInteractionStorage& interactions,
            const SphereStorage::ConstDeviceView& spheres,
            const SpatialGridStorage::SpatialGridView& sphereSpatialGrid,
            const NeighborRangeStorage::ConstDeviceView& neighborRanges,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            const int* const* slaveParticleIndices,
            bool assembleForcesImmediately,
            cudaStream_t stream)
        {
            const auto hitBytes = neighborRanges.size_ == 0
                ? gpuSearch::contactHitBytes(spheres.size_, k_maxCachedSlavesPerSphere * sizeof(int)) : 0;
            auto* slaveIndexCache = static_cast<int*>(graph.contactCache(hitBytes));
            const auto launchContactPass = [&](
                const auto& contactRanges, const auto& contacts,
                const auto& contactHistoryRanges, const auto& contactHistories)
            {
                const auto searchKernel = contacts.size_ > 0
                    ? searchSphereSphereContactsKernel<true> : searchSphereSphereContactsKernel<false>;
                const int sphereBlockCount = gpuSearch::computeBlockCount(static_cast<int>(spheres.size_));
                searchKernel<<<sphereBlockCount, gpuSearch::k_threadsPerBlock, 0, stream>>>(
                    contactRanges, contacts, contactHistoryRanges, contactHistories,
                    neighborRanges, slaveParticleIndices, spheres, sphereSpatialGrid, domainLength, periodicAxes,
                    slaveIndexCache, assembleForcesImmediately);
                throwOnCudaError(cudaGetLastError());
            };
            gpuSearch::launchCountAndFillSphereContacts(
                graph, interactions, launchContactPass, gpuSearch::SearchTable::SphereContacts, stream);
        }

        /// Counts or writes one owner's buffered slave sphere indices at its current reference position.
        /// @tparam t_writeNeighborRows True to fill previously scanned owner ranges.
        template <bool t_writeNeighborRows>
        __global__ void buildSphereSphereVerletNeighborsKernel(
            NeighborRangeStorage::DeviceView neighborRanges,
            int* const* slaveParticleIndices,
            SphereStorage::ConstDeviceView spheres,
            SpatialGridStorage::SpatialGridView sphereSpatialGrid,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            Real particleVerletSkin)
        {
            const int sortedParticleRow = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (sortedParticleRow >= static_cast<int>(spheres.size_))
            {
                return;
            }
            const int masterParticleIndex =
                sphereSpatialGrid.sortedParticles_.get<SortedGridParticle::ParticleIndexField>(sortedParticleRow);
            const auto masterSphere = spheres.row(masterParticleIndex);
            const auto neighborRange = neighborRanges.row(masterParticleIndex);
            int firstNeighborRow = 0;
            int neighborCount = 0;
            if constexpr (t_writeNeighborRows)
            {
                const int ownerNeighborCount = neighborRange.get<NeighborRange::CountField>();
                if (ownerNeighborCount == 0)
                {
                    return;
                }
                firstNeighborRow = neighborRange.get<NeighborRange::EndOffsetField>() - ownerNeighborCount;
            }
            else if (masterSphere.get<PointMass::InverseMassField>() == 0)
            {
                neighborRange.get<NeighborRange::CountField>() = 0;
                return;
            }

            const Vec3 masterPosition = masterSphere.get<PointMass::PositionField>();
            const Real masterRadius = masterSphere.get<Sphere::RadiusField>();
            const Real masterSearchRadius = masterRadius + particleVerletSkin;
            const int masterSpatialGridLevelIndex =
                gpuSearch::findSpatialGridLevelIndexForSortedParticleRow(sphereSpatialGrid, sortedParticleRow);
            gpuSearch::visitContactCandidates(
                sphereSpatialGrid, spheres, masterPosition,
                [&](int slaveParticleIndex, const auto& slaveSphere, const Vec3& slavePosition)
                {
                    const Real slaveRadius = slaveSphere.template get<Sphere::RadiusField>();
                    if (isContactPairOwner(
                            masterParticleIndex, slaveParticleIndex, masterRadius, slaveRadius,
                            slaveSphere.template get<PointMass::InverseMassField>()) &&
                        hasBoundingSphereOverlap(masterPosition, slavePosition, masterSearchRadius, slaveRadius))
                    {
                        // Distinct coincident spheres may separate into a valid contact before the next rebuild.
                        if constexpr (t_writeNeighborRows)
                        {
                            (*slaveParticleIndices)[firstNeighborRow + neighborCount] = slaveParticleIndex;
                        }
                        ++neighborCount;
                    }
                },
                masterSearchRadius, masterSpatialGridLevelIndex, domainLength, periodicAxes);
            if constexpr (!t_writeNeighborRows)
            {
                neighborRange.get<NeighborRange::CountField>() = neighborCount;
            }
        }

        /// Replaces sphere candidate ranges and snapshots all current centers on the search stream.
        void launchBuildSphereSphereVerletNeighbors(
            gpuSearch::DEMStepGraph& graph,
            SphereRelatedVerletStorage& verletNeighbors,
            const SphereStorage& spheres,
            const SpatialGridStorage::SpatialGridView& sphereSpatialGrid,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            Real particleVerletSkin,
            cudaStream_t stream)
        {
            auto& neighborRanges = verletNeighbors.neighborRanges();
            auto& slaveParticleIndices = verletNeighbors.slaveParticleIndices();
            const auto sphereView = spheres.readOnlyDevice();
            const auto neighborRangeView = neighborRanges.device();
            const int blockCount = gpuSearch::computeBlockCount(static_cast<int>(sphereView.size_));
            buildSphereSphereVerletNeighborsKernel<false><<<blockCount, gpuSearch::k_threadsPerBlock, 0, stream>>>(
                neighborRangeView, nullptr, sphereView, sphereSpatialGrid,
                domainLength, periodicAxes, particleVerletSkin);
            throwOnCudaError(cudaGetLastError());
            graph.launchScan(
                neighborRanges, gpuSearch::SearchTable::SphereNeighbors, slaveParticleIndices.deviceRowCount(), stream);
            auto* slaveIndices = graph.slaveParticleIndices(
                gpuSearch::SearchTable::SphereNeighbors, slaveParticleIndices.device().data_);
            buildSphereSphereVerletNeighborsKernel<true><<<blockCount, gpuSearch::k_threadsPerBlock, 0, stream>>>(
                neighborRangeView, slaveIndices, sphereView, sphereSpatialGrid,
                domainLength, periodicAxes, particleVerletSkin);
            throwOnCudaError(cudaGetLastError());
            const auto referencePositions = verletNeighbors.masterReferencePositions().device();
            const auto positions = spheres.device<PointMass::PositionField>();
            throwOnCudaError(cudaMemcpyAsync(
                referencePositions.data_, positions.data_, positions.size_ * sizeof(Vec3),
                cudaMemcpyDeviceToDevice, stream));
        }

        /// Records direct detection or a buffered search. A reusable graph decides when to rebuild on device.
        void launchSphereSphereContactPasses(
            gpuSearch::DEMStepGraph& graph,
            SphereRelatedInteractionStorage& interactions,
            SphereRelatedVerletStorage& verletNeighbors,
            const SphereStorage& spheres,
            const SpatialGridStorage& sphereSpatialGrid,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            Real particleVerletSkin,
            bool assembleForcesImmediately,
            cudaStream_t stream)
        {
            const auto sphereView = spheres.readOnlyDevice();
            if (particleVerletSkin == 0 || sphereView.size_ == 0)
            {
                launchDetectSphereSphereContacts(
                    graph, interactions, sphereView, sphereSpatialGrid.readOnlyDevice(),
                    NeighborRangeStorage::ConstDeviceView{NeighborRangeStorage::DeviceView{}},
                    domainLength, periodicAxes, nullptr, assembleForcesImmediately, stream);
                return;
            }

            if (!verletNeighbors.hasValidNeighbors())
            {
                const auto rebuild = [&](cudaStream_t rebuildStream)
                {
                    launchBuildSphereSphereVerletNeighbors(
                        graph, verletNeighbors, spheres, sphereSpatialGrid.readOnlyDevice(), domainLength, periodicAxes,
                        particleVerletSkin, rebuildStream);
                };
                graph.recordRebuild(rebuild, gpuSearch::Rebuild::SpherePairs, stream);
            }
            launchDetectSphereSphereContacts(
                graph, interactions, sphereView, sphereSpatialGrid.readOnlyDevice(),
                verletNeighbors.neighborRanges().readOnlyDevice(), domainLength, periodicAxes,
                graph.slaveParticleIndices(
                    gpuSearch::SearchTable::SphereNeighbors, verletNeighbors.slaveParticleIndices().device().data_),
                assembleForcesImmediately, stream);
        }
    } // namespace

    void launchSearchSphereSphereContacts(
        gpuSearch::DEMStepGraph& graph,
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        cudaStream_t stream)
    {
        launchSphereSphereContactPasses(
            graph, interactions, verletNeighbors, spheres, sphereSpatialGrid, domainLength, periodicAxes,
            particleVerletSkin, true, stream);
    }

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereSpatialGrid,
        cudaStream_t stream)
    {
        return launchSearchSphereSphereContacts(
            interactions, spheres, sphereSpatialGrid, {}, {}, stream);
    }

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream)
    {
        SphereRelatedVerletStorage emptyVerletNeighbors;
        const auto recordSearch = [&](gpuSearch::DEMStepGraph& graph, cudaStream_t searchStream)
        {
            launchSphereSphereContactPasses(
                graph, interactions, emptyVerletNeighbors, spheres, sphereSpatialGrid,
                domainLength, periodicAxes, 0, false, searchStream);
        };
        return gpuSearch::launchStandaloneSphereSearch(
            interactions, emptyVerletNeighbors, recordSearch, gpuSearch::SearchTable::SphereContacts, stream);
    }

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        SpatialGridStorage& sphereSpatialGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        cudaStream_t stream)
    {
        if (particleVerletSkin > 0 && spheres.size() != 0)
        {
            gpuSearch::launchCheckSphereVerletNeighbors(verletNeighbors, spheres, nullptr, particleVerletSkin, stream);
        }
        const auto recordSearch = [&](gpuSearch::DEMStepGraph& graph, cudaStream_t searchStream)
        {
            if (particleVerletSkin > 0 && spheres.size() != 0 && !verletNeighbors.hasValidNeighbors())
            {
                launchUpdateParticleGridCellMapping(
                    sphereSpatialGrid, spheres, domainLength, periodicAxes, searchStream);
            }
            launchSphereSphereContactPasses(
                graph, interactions, verletNeighbors, spheres, sphereSpatialGrid,
                domainLength, periodicAxes, particleVerletSkin, false, searchStream);
        };
        const int contactCount = gpuSearch::launchStandaloneSphereSearch(
            interactions, verletNeighbors, recordSearch, gpuSearch::SearchTable::SphereContacts, stream);
        if (particleVerletSkin > 0 && spheres.size() != 0)
        {
            verletNeighbors.markNeighborsValid();
        }
        return contactCount;
    }
} // namespace fundem
