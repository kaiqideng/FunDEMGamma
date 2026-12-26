/// @file sphereLevelSetContactSearchKernel.cu
#include "contactSearchKernel.h"

#include "contactSearchDevice.h"

#include <type_traits>

namespace fundem
{
    namespace
    {
        /// Counts or stores only the original level-set particle indices inside each sphere's expanded search radius.
        /// @tparam t_writeNeighborRows True to write the candidate rows after their per-sphere scan.
        template <bool t_writeNeighborRows>
        __global__ void buildSphereLevelSetVerletNeighborsKernel(
            NeighborRangeStorage::DeviceView neighborRanges,
            int* const* slaveParticleIndices,
            SphereStorage::ConstDeviceView spheres,
            LevelSetParticleStorage::ConstDeviceView levelSetParticles,
            GeometryStorage::DeviceView geometries,
            SpatialGridStorage::SpatialGridView levelSetParticleSpatialGrid,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            Real particleVerletSkin)
        {
            const int masterParticleIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (masterParticleIndex >= static_cast<int>(spheres.size_))
            {
                return;
            }
            const auto masterNeighborRange = neighborRanges.row(masterParticleIndex);
            int firstNeighborRow = 0;
            int neighborCount = 0;
            if constexpr (t_writeNeighborRows)
            {
                const int ownerNeighborCount = masterNeighborRange.get<NeighborRange::CountField>();
                if (ownerNeighborCount == 0)
                {
                    return;
                }
                firstNeighborRow = masterNeighborRange.get<NeighborRange::EndOffsetField>() - ownerNeighborCount;
            }
            const auto masterSphere = spheres.row(masterParticleIndex);
            const Vec3 masterPosition = masterSphere.get<PointMass::PositionField>();
            const Real masterInverseMass = masterSphere.get<PointMass::InverseMassField>();
            const Real masterSearchRadius = masterSphere.get<Sphere::RadiusField>() + particleVerletSkin;
            visitContactCandidates(
                levelSetParticleSpatialGrid, levelSetParticles, masterPosition,
                [&](int slaveParticleIndex, const auto& slaveParticle, const Vec3& slavePosition)
                {
                    if (masterInverseMass == 0 && slaveParticle.template get<PointMass::InverseMassField>() == 0)
                    {
                        return;
                    }
                    // A center-based bound permits arbitrary LS rotations before the next rebuild.
                    const int slaveGeometryIndex = slaveParticle.template get<LevelSetParticle::GeometryIndexField>();
                    const Real slaveSearchBoundingRadius =
                        geometries.geometries_.get<LevelSetGeometry::SearchBoundingRadiusField>(slaveGeometryIndex);
                    if (hasBoundingSphereOverlap(
                        masterPosition, slavePosition, masterSearchRadius, slaveSearchBoundingRadius))
                    {
                        if constexpr (t_writeNeighborRows)
                        {
                            (*slaveParticleIndices)[firstNeighborRow + neighborCount] = slaveParticleIndex;
                        }
                        ++neighborCount;
                    }
                },
                masterSearchRadius, 0, domainLength, periodicAxes);
            if constexpr (!t_writeNeighborRows)
            {
                masterNeighborRange.get<NeighborRange::CountField>() = neighborCount;
            }
        }

        /// Replaces buffered mixed candidates and both reference center arrays on stream.
        /// @param[in,out] verletNeighbors Invalid table for the current sphere and level-set counts.
        void launchBuildSphereLevelSetVerletNeighbors(
            CudaSolverGraph& cudaSolverGraph,
            SphereRelatedVerletStorage& verletNeighbors,
            const SphereStorage& spheres,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const SpatialGridStorage& levelSetParticleSpatialGrid,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            Real particleVerletSkin,
            cudaStream_t stream)
        {
            auto& ranges = verletNeighbors.neighborRanges();
            auto& slaveParticleIndices = verletNeighbors.slaveParticleIndices();
            const auto sphereView = spheres.readOnlyDevice();
            const auto levelSetParticleView = levelSetParticles.readOnlyDevice();
            const auto levelSetParticleSpatialGridView = levelSetParticleSpatialGrid.readOnlyDevice();
            const auto geometryView = geometries.contactSearchDevice();
            const int blockCount = computeContactSearchBlockCount(static_cast<int>(sphereView.size_));
            buildSphereLevelSetVerletNeighborsKernel<false><<<blockCount, k_contactSearchThreadsPerBlock, 0, stream>>>(
                ranges.device(), nullptr, sphereView, levelSetParticleView,
                geometryView, levelSetParticleSpatialGridView,
                domainLength, periodicAxes, particleVerletSkin);
            throwOnCudaError(cudaGetLastError());
            cudaSolverGraph.launchScan(
                ranges, SearchTable::MixedNeighbors, slaveParticleIndices.deviceRowCount(), stream);
            auto* slaveIndices = cudaSolverGraph.slaveParticleIndices(
                SearchTable::MixedNeighbors, slaveParticleIndices.device().data_);
            buildSphereLevelSetVerletNeighborsKernel<true><<<blockCount, k_contactSearchThreadsPerBlock, 0, stream>>>(
                ranges.device(), slaveIndices, sphereView, levelSetParticleView,
                geometryView, levelSetParticleSpatialGridView,
                domainLength, periodicAxes, particleVerletSkin);
            throwOnCudaError(cudaGetLastError());

            const auto masterReferences = verletNeighbors.masterReferencePositions().device();
            const auto slaveReferences = verletNeighbors.slaveReferencePositions().device();
            throwOnCudaError(cudaMemcpyAsync(
                masterReferences.data_, spheres.device<PointMass::PositionField>().data_,
                sphereView.size_ * sizeof(Vec3), cudaMemcpyDeviceToDevice, stream));
            throwOnCudaError(cudaMemcpyAsync(
                slaveReferences.data_, levelSetParticles.device<PointMass::PositionField>().data_,
                levelSetParticleView.size_ * sizeof(Vec3), cudaMemcpyDeviceToDevice, stream));
        }

        /// Counts or writes a sphere master's contacts with candidate level-set fields.
        /// @tparam t_candidateSource Level-set particle spatial grid view or buffered per-sphere neighbor ranges.
        /// @param contacts An empty view counts contacts. A populated view receives the scanned rows.
        template <class t_candidateSource>
        __global__ void searchSphereLevelSetContactsKernel(
            NeighborRangeStorage::DeviceView contactRanges,
            SphereRelatedContactStorage::DeviceView contacts,
            ContactHistoryRangeStorage::ConstDeviceView contactHistoryRanges,
            SphereRelatedContactHistoryStorage::ConstDeviceView contactHistories,
            SphereStorage::ConstDeviceView spheres,
            LevelSetParticleStorage::ConstDeviceView levelSetParticles,
            GeometryStorage::DeviceView geometries,
            t_candidateSource candidates,
            Real* levelSetHitCache,
            int cacheSlotsPerSphere,
            const int* const* slaveParticleIndices,
            Vec3 minimumBoundary,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            bool assembleForcesImmediately)
        {
            const int masterParticleIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (masterParticleIndex >= static_cast<int>(spheres.size_))
            {
                return;
            }
            int firstContactRow = 0;
            int contactCount = 0;
            const bool writeContactRows = contacts.size_ > 0;
            int ownerContactCount = 0;
            if (writeContactRows)
            {
                ownerContactCount = contactRanges.get<NeighborRange::CountField>(masterParticleIndex);
                if (ownerContactCount == 0)
                {
                    return;
                }
                firstContactRow =
                    contactRanges.get<NeighborRange::EndOffsetField>(masterParticleIndex) - ownerContactCount;
            }
            const auto masterSphere = spheres.row(masterParticleIndex);
            const Vec3 masterPosition = masterSphere.get<PointMass::PositionField>();
            const Real masterRadius = masterSphere.get<Sphere::RadiusField>();
            const Real masterInverseMass = masterSphere.get<PointMass::InverseMassField>();
            const std::size_t cacheSize = cacheSlotsPerSphere * spheres.size_;
            if (writeContactRows && levelSetHitCache && ownerContactCount <= cacheSlotsPerSphere)
            {
                for (int contactRank = 0; contactRank < ownerContactCount; ++contactRank)
                {
                    Vec3 contactNormal;
                    Real overlap;
                    const int slaveParticleIndex = loadLevelSetHit(
                        contactNormal, overlap, levelSetHitCache, cacheSize,
                        contactRank * spheres.size_ + masterParticleIndex);
                    const Real slaveInverseMass =
                        levelSetParticles.get<PointMass::InverseMassField>(slaveParticleIndex);
                    const Vec3 contactPoint = masterPosition - (masterRadius - 0.5 * overlap) * contactNormal;
                    writeSphereRelatedContact(
                        contactHistoryRanges, contactHistories, contactPoint, contactNormal,
                        contacts, firstContactRow + contactRank,
                        masterParticleIndex, slaveParticleIndex, overlap, masterRadius,
                        computeEffectiveMass(masterInverseMass, slaveInverseMass), assembleForcesImmediately);
                }
                return;
            }
            const auto detectCandidate = [&](
                int slaveParticleIndex, const auto& slaveParticle, const Vec3& slavePosition)
            {
                const Real slaveInverseMass = slaveParticle.template get<PointMass::InverseMassField>();
                if constexpr (std::is_same_v<t_candidateSource, SpatialGridStorage::SpatialGridView>)
                {
                    // Cached neighbors already exclude pairs with two infinite masses.
                    if (masterInverseMass == 0 && slaveInverseMass == 0)
                    {
                        return;
                    }
                }
                const int slaveGeometryIndex =
                    slaveParticle.template get<LevelSetParticle::GeometryIndexField>();
                const auto slaveGeometry = geometries.geometries_.row(slaveGeometryIndex);
                const Quaternion slaveOrientation = slaveParticle.template get<RigidBody::OrientationField>();
                Vec3 nearestSdfGridNodeOffset;
                Real sdfCornerSignedDistances[8];
                if (!sampleSlaveSdfCell(
                    nearestSdfGridNodeOffset, sdfCornerSignedDistances,
                    masterPosition,
                    slavePosition, slaveOrientation,
                    geometries, slaveGeometryIndex,
                    masterRadius, slaveInverseMass == 0))
                {
                    return;
                }
                const Real inverseSdfGridSpacing = slaveGeometry.get<LevelSetGeometry::InverseGridSpacingField>();
                Vec3 contactPoint, contactNormal;
                Real overlap;
                if (detectSphereLevelSetContact(
                    contactPoint, contactNormal, overlap,
                    masterPosition, slaveOrientation,
                    nearestSdfGridNodeOffset, sdfCornerSignedDistances,
                    inverseSdfGridSpacing, masterRadius))
                {
                    if (writeContactRows)
                    {
                        writeSphereRelatedContact(
                            contactHistoryRanges, contactHistories,
                            contactPoint, contactNormal,
                            contacts, firstContactRow + contactCount,
                            masterParticleIndex, slaveParticleIndex,
                            overlap, masterRadius,
                            computeEffectiveMass(masterInverseMass, slaveInverseMass),
                            assembleForcesImmediately);
                    }
                    else if (levelSetHitCache != nullptr && contactCount < cacheSlotsPerSphere)
                    {
                        saveLevelSetHit(
                            contactNormal, levelSetHitCache, cacheSize,
                            contactCount * spheres.size_ + masterParticleIndex,
                            overlap, slaveParticleIndex);
                    }
                    ++contactCount;
                }
            };
            if constexpr (std::is_same_v<t_candidateSource, SpatialGridStorage::SpatialGridView>)
            {
                visitContactCandidates(
                    candidates, levelSetParticles, masterPosition, detectCandidate,
                    masterRadius, 0, domainLength, periodicAxes);
            }
            else
            {
                const auto neighborRange = candidates.row(masterParticleIndex);
                const int endOffset = neighborRange.template get<NeighborRange::EndOffsetField>();
                const int beginOffset = endOffset - neighborRange.template get<NeighborRange::CountField>();
                const bool isPeriodic = hasPeriodicAxes(periodicAxes);
                const Vec3 foldedMasterPosition = isPeriodic
                    ? wrapPeriodicPosition(masterPosition, minimumBoundary, domainLength, periodicAxes)
                    : masterPosition;
                for (int neighborRow = beginOffset; neighborRow < endOffset; ++neighborRow)
                {
                    const int slaveParticleIndex = (*slaveParticleIndices)[neighborRow];
                    const auto slaveParticle = levelSetParticles.row(slaveParticleIndex);
                    Vec3 slavePosition = slaveParticle.get<PointMass::PositionField>();
                    if (isPeriodic)
                    {
                        cuda::std::array<int, 3> slaveImageIndex{};
                        slavePosition = computePeriodicSlavePosition(
                            slaveImageIndex, masterPosition, foldedMasterPosition,
                            slavePosition, minimumBoundary, domainLength, periodicAxes);
                    }
                    detectCandidate(slaveParticleIndex, slaveParticle, slavePosition);
                }
            }
            if (!writeContactRows)
            {
                contactRanges.get<NeighborRange::CountField>(masterParticleIndex) = contactCount;
            }
        }

        /// Counts and fills exact mixed contacts using current poses and the specified source on stream.
        /// @tparam t_candidateSource Level-set particle spatial grid or buffered sphere neighbors.
        /// @param[in,out] interactions Current contacts and matching owner ranges.
        template <class t_candidateSource>
        void launchDetectSphereLevelSetContacts(
            CudaSolverGraph& cudaSolverGraph,
            SphereRelatedInteractionStorage& interactions,
            const SphereStorage& spheres,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const t_candidateSource& candidates,
            const Vec3& minimumBoundary,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            const int* const* slaveParticleIndices,
            bool assembleForcesImmediately,
            cudaStream_t stream)
        {
            const auto sphereView = spheres.readOnlyDevice();
            const auto levelSetParticleView = levelSetParticles.readOnlyDevice();
            const auto geometryView = geometries.contactSearchDevice();
            const auto historyCapacity = interactions.contactHistories().deviceRowCount();
            const int cacheSlotsPerSphere = mixedHitSlots(
                sphereView.size_, levelSetParticleView.size_, historyCapacity);
            auto* levelSetHitCache = levelSetContactHitCache(
                cudaSolverGraph, sphereView.size_, historyCapacity, cacheSlotsPerSphere);
            const auto launchContactPass = [&](
                const auto& contactRanges, const auto& contacts,
                const auto& contactHistoryRanges, const auto& contactHistories)
            {
                const int sphereBlockCount = computeContactSearchBlockCount(static_cast<int>(sphereView.size_));
                searchSphereLevelSetContactsKernel<<<sphereBlockCount, k_contactSearchThreadsPerBlock, 0, stream>>>(
                    contactRanges, contacts,
                    contactHistoryRanges, contactHistories,
                    sphereView, levelSetParticleView,
                    geometryView, candidates, levelSetHitCache, cacheSlotsPerSphere,
                    slaveParticleIndices, minimumBoundary,
                    domainLength, periodicAxes, assembleForcesImmediately);
                throwOnCudaError(cudaGetLastError());
            };
            launchCountAndFillSphereContacts(
                cudaSolverGraph, interactions, launchContactPass, SearchTable::MixedContacts, stream);
        }

        /// Records direct detection or a buffered search. A reusable graph decides when to rebuild on device.
        void launchSphereLevelSetContactPasses(
            CudaSolverGraph& cudaSolverGraph,
            SphereRelatedInteractionStorage& interactions,
            SphereRelatedVerletStorage& verletNeighbors,
            const SphereStorage& spheres,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const SpatialGridStorage& levelSetParticleSpatialGrid,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            Real particleVerletSkin,
            bool assembleForcesImmediately,
            cudaStream_t stream)
        {
            if (particleVerletSkin == 0 || spheres.size() == 0 || levelSetParticles.size() == 0)
            {
                launchDetectSphereLevelSetContacts(
                    cudaSolverGraph, interactions, spheres, levelSetParticles, geometries,
                    levelSetParticleSpatialGrid.readOnlyDevice(), levelSetParticleSpatialGrid.minimumBoundary(),
                    domainLength, periodicAxes, nullptr, assembleForcesImmediately, stream);
                return;
            }

            if (!verletNeighbors.hasValidNeighbors())
            {
                const auto rebuild = [&](cudaStream_t rebuildStream)
                {
                    launchBuildSphereLevelSetVerletNeighbors(
                        cudaSolverGraph, verletNeighbors, spheres, levelSetParticles, geometries, levelSetParticleSpatialGrid,
                        domainLength, periodicAxes, particleVerletSkin, rebuildStream);
                };
                cudaSolverGraph.recordRebuild(rebuild, Rebuild::MixedPairs, stream);
            }
            launchDetectSphereLevelSetContacts(
                cudaSolverGraph, interactions, spheres, levelSetParticles, geometries,
                verletNeighbors.neighborRanges().readOnlyDevice(), levelSetParticleSpatialGrid.minimumBoundary(),
                domainLength, periodicAxes,
                cudaSolverGraph.slaveParticleIndices(
                    SearchTable::MixedNeighbors, verletNeighbors.slaveParticleIndices().device().data_),
                assembleForcesImmediately, stream);
        }
    } // namespace

    void launchSearchSphereLevelSetContacts(
        CudaSolverGraph& cudaSolverGraph,
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        cudaStream_t stream)
    {
        launchSphereLevelSetContactPasses(
            cudaSolverGraph, interactions, verletNeighbors, spheres, levelSetParticles, geometries, levelSetParticleSpatialGrid,
            domainLength, periodicAxes, particleVerletSkin, true, stream);
    }

    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        cudaStream_t stream)
    {
        return launchSearchSphereLevelSetContacts(
            interactions, spheres, levelSetParticles, geometries, levelSetParticleSpatialGrid, {}, {}, stream);
    }

    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream)
    {
        SphereRelatedVerletStorage emptyVerletNeighbors;
        return launchSearchSphereLevelSetContacts(
            interactions, emptyVerletNeighbors, spheres, levelSetParticles, geometries, levelSetParticleSpatialGrid,
            domainLength, periodicAxes, 0, stream);
    }

    void launchCheckSphereLevelSetVerletNeighbors(
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        Real particleVerletSkin,
        cudaStream_t stream)
    {
        launchCheckSphereVerletNeighbors(
            verletNeighbors, spheres, &levelSetParticles, particleVerletSkin, stream);
    }

    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        cudaStream_t stream)
    {
        const auto recordSearch = [&](CudaSolverGraph& cudaSolverGraph, cudaStream_t searchStream)
        {
            launchSphereLevelSetContactPasses(
                cudaSolverGraph, interactions, verletNeighbors, spheres, levelSetParticles, geometries,
                levelSetParticleSpatialGrid, domainLength, periodicAxes, particleVerletSkin, false, searchStream);
        };
        const int contactCount = launchStandaloneSphereSearch(
            interactions, verletNeighbors, recordSearch, SearchTable::MixedContacts, stream);
        if (particleVerletSkin > 0 && spheres.size() > 0 && levelSetParticles.size() > 0)
        {
            verletNeighbors.markNeighborsValid();
        }
        return contactCount;
    }
} // namespace fundem
