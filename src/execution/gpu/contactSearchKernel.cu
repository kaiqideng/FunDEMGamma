/// @file contactSearchKernel.cu
#include "contactSearchKernel.h"

#include "contactSearchDevice.h"
#include "execution/sharedCore/levelSetParticleVerlet.h"
#include "math/FixedArray.h"

#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <cmath>
#include <limits>

namespace fundem::gpuSearch
{
    namespace
    {
        /// Reduces squared motions of sphere and level-set centers, including prescribed bodies.
        /// @tparam t_mixed True for one maximum per population. False for the top two distinct spheres.
        template <bool t_mixed>
        __global__ void reduceSphereVerletDisplacementsKernel(
            const Vec3* spherePositions,
            const Vec3* sphereReferences,
            const Vec3* levelSetPositions,
            const Vec3* levelSetReferences,
            std::size_t sphereCount,
            std::size_t levelSetCount,
            unsigned long long* squaredMaxima)
        {
            using BlockReduction = cub::BlockReduce<double2, k_threadsPerBlock>;
            __shared__ BlockReduction::TempStorage reduction;
            const auto particleIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            double2 squaredDisplacements{};
            if (particleIndex < sphereCount)
            {
                squaredDisplacements.x =
                    distanceSquared(spherePositions[particleIndex], sphereReferences[particleIndex]);
            }
            if constexpr (t_mixed)
            {
                if (particleIndex < levelSetCount)
                {
                    squaredDisplacements.y =
                        distanceSquared(levelSetPositions[particleIndex], levelSetReferences[particleIndex]);
                }
            }

            const auto mergeMaxima = [](double2 left, double2 right)
            {
                const Real largest = detail::max(left.x, right.x);
                Real second = detail::max(left.y, right.y);
                if constexpr (!t_mixed)
                {
                    // A tie retains both sphere rows. No sphere contributes to both input groups.
                    second = detail::max(second, left.x < right.x ? left.x : right.x);
                }
                return make_double2(largest, second);
            };
            const auto blockMaxima = BlockReduction(reduction).Reduce(squaredDisplacements, mergeMaxima);
            if (threadIdx.x == 0)
            {
                // Nonnegative doubles preserve order as unsigned bits. Each losing or displaced
                // block maximum enters the runner-up reduction exactly once, regardless of block order.
                const auto largest = static_cast<unsigned long long>(__double_as_longlong(blockMaxima.x));
                auto second = static_cast<unsigned long long>(__double_as_longlong(blockMaxima.y));
                const auto previous = atomicMax(squaredMaxima, largest);
                if constexpr (!t_mixed)
                {
                    const auto runnerUp = largest < previous ? largest : previous;
                    second = runnerUp > second ? runnerUp : second;
                }
                atomicMax(squaredMaxima + 1, second);
            }
        }

        using ReferencePoses = HostDeviceStorage<LevelSetParticleVerletReferencePose>;

        // Both levels use the same reduction. Each entry holds a master, slave and distinct-pair bound.
        using PairDisplacementBounds = FixedArray<Real, 3>;
        using LevelSetDisplacementBounds = FixedArray<PairDisplacementBounds, 2>;
        constexpr int k_particlePairs = 0;
        constexpr int k_surfaceNodes = 1;
        constexpr int k_masterMotion = 0;
        constexpr int k_slaveMotion = 1;
        constexpr int k_pairMotion = 2;

        /// Merges disjoint groups so a particle cannot be paired with itself.
        __device__ PairDisplacementBounds mergePairBounds(
            const PairDisplacementBounds& left, const PairDisplacementBounds& right)
        {
            return {detail::max(left[k_masterMotion], right[k_masterMotion]),
                    detail::max(left[k_slaveMotion], right[k_slaveMotion]),
                    mergeLevelSetPairDisplacementBounds(
                        left[k_masterMotion], left[k_slaveMotion], left[k_pairMotion],
                        right[k_masterMotion], right[k_slaveMotion], right[k_pairMotion])};
        }

        /// Applies the same merge to particle and surface-node references.
        __device__ LevelSetDisplacementBounds mergeLevelSetBounds(
            const LevelSetDisplacementBounds& left, const LevelSetDisplacementBounds& right)
        {
            return {mergePairBounds(left[k_particlePairs], right[k_particlePairs]),
                    mergePairBounds(left[k_surfaceNodes], right[k_surfaceNodes])};
        }

        // Each reduction combines disjoint particle groups, including the cross-block pass.
        using LevelSetReduction = cub::BlockReduce<LevelSetDisplacementBounds, k_threadsPerBlock>;

        constexpr Real k_missingDisplacement = -std::numeric_limits<Real>::infinity();

        /// Negative infinity excludes an absent master or slave from all cross-group pairs.
        __device__ LevelSetDisplacementBounds emptyLevelSetBounds()
        {
            const PairDisplacementBounds empty{k_missingDisplacement, k_missingDisplacement, 0};
            return {empty, empty};
        }

        /// Reduces motion relative to the two reference poses into one result per thread block.
        __global__ void reduceLevelSetDisplacementsKernel(
            LevelSetParticleStorage::ConstDeviceView levelSetParticles,
            GeometryStorage::DeviceView geometries,
            ReferencePoses::ConstDeviceView particleReferences,
            ReferencePoses::ConstDeviceView surfaceNodeReferences,
            LevelSetDisplacementBounds* blockBounds)
        {
            __shared__ LevelSetReduction::TempStorage reduction;
            const int particleIndex = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            LevelSetDisplacementBounds levelSetDisplacementBounds = emptyLevelSetBounds();
            if (particleIndex < levelSetParticles.size_)
            {
                const auto particle = levelSetParticles.row(particleIndex);
                const auto geometry = geometries.geometries_.row(particle.get<LevelSetParticle::GeometryIndexField>());
                const Vec3 position = particle.get<PointMass::PositionField>();
                const Quaternion orientation = particle.get<RigidBody::OrientationField>();
                const bool canOwnContact = particle.get<PointMass::InverseMassField>() != 0;
                const auto envelopeAxis = canOwnContact ? LevelSetVerletEnvelopeAxis::None
                    : geometry.get<LevelSetGeometry::VerletEnvelopeAxisField>();
                const Real slaveRotationBoundingRadius = envelopeAxis != LevelSetVerletEnvelopeAxis::None
                    ? geometry.get<LevelSetGeometry::VerletEnvelopeBoundingRadiusField>()
                    : geometry.get<LevelSetGeometry::GridBoundingRadiusField>();
                const auto computeSlaveDisplacement = [&](
                    const Vec3& referencePosition,
                    const Quaternion& referenceOrientation)
                {
                    return envelopeAxis != LevelSetVerletEnvelopeAxis::None
                        ? computeLevelSetParticleVerletEnvelopeDisplacement(
                            position, referencePosition, orientation, referenceOrientation,
                            envelopeAxis, slaveRotationBoundingRadius)
                        : computeLevelSetParticleVerletPointDisplacement(
                            position, referencePosition, orientation, referenceOrientation,
                            slaveRotationBoundingRadius);
                };
                const auto particleReferencePose = particleReferences.row(particleIndex);
                const Vec3 referencePosition =
                    particleReferencePose.get<LevelSetParticleVerletReferencePose::PositionField>();
                const Quaternion referenceOrientation =
                    particleReferencePose.get<LevelSetParticleVerletReferencePose::OrientationField>();
                if (canOwnContact)
                {
                    levelSetDisplacementBounds[k_particlePairs][k_masterMotion] = norm(position - referencePosition);
                }
                levelSetDisplacementBounds[k_particlePairs][k_slaveMotion] =
                    computeSlaveDisplacement(referencePosition, referenceOrientation);
                if (surfaceNodeReferences.size_ != 0)
                {
                    const auto surfaceNodeReferencePose = surfaceNodeReferences.row(particleIndex);
                    const Vec3 nodeReferencePosition =
                        surfaceNodeReferencePose.get<LevelSetParticleVerletReferencePose::PositionField>();
                    const Quaternion nodeReferenceOrientation =
                        surfaceNodeReferencePose.get<LevelSetParticleVerletReferencePose::OrientationField>();
                    if (canOwnContact)
                    {
                        levelSetDisplacementBounds[k_surfaceNodes][k_masterMotion] =
                            computeLevelSetParticleVerletPointDisplacement(
                                position,
                                nodeReferencePosition,
                                orientation,
                                nodeReferenceOrientation,
                                geometry.get<LevelSetGeometry::BoundingRadiusField>());
                    }
                    levelSetDisplacementBounds[k_surfaceNodes][k_slaveMotion] = computeSlaveDisplacement(
                        nodeReferencePosition, nodeReferenceOrientation);
                }
            }

            const auto blockDisplacementBounds =
                LevelSetReduction(reduction).Reduce(levelSetDisplacementBounds, mergeLevelSetBounds);
            if (threadIdx.x == 0)
            {
                blockBounds[blockIdx.x] = blockDisplacementBounds;
            }
        }

        // Each pair type occupies two slots in the shared displacement workspace.
        constexpr int k_sphereSphereOffset = 0;
        constexpr int k_sphereLevelSetOffset = 2;
        constexpr int k_levelSetLevelSetOffset = 4;
        constexpr int k_displacementCount = 6;

        /// Combines all thread blocks and writes the two level-set bounds in meters.
        __global__ void finishLevelSetDisplacementsKernel(
            const LevelSetDisplacementBounds* blockBounds,
            int blockCount,
            Real* pairDisplacements)
        {
            __shared__ LevelSetReduction::TempStorage reduction;
            LevelSetDisplacementBounds levelSetDisplacementBounds = emptyLevelSetBounds();
            for (int blockIndex = threadIdx.x; blockIndex < blockCount; blockIndex += blockDim.x)
            {
                levelSetDisplacementBounds = mergeLevelSetBounds(levelSetDisplacementBounds, blockBounds[blockIndex]);
            }
            const auto combinedDisplacementBounds =
                LevelSetReduction(reduction).Reduce(levelSetDisplacementBounds, mergeLevelSetBounds);
            if (threadIdx.x == 0)
            {
                pairDisplacements[k_particlePairs] = combinedDisplacementBounds[k_particlePairs][k_pairMotion];
                pairDisplacements[k_surfaceNodes] = combinedDisplacementBounds[k_surfaceNodes][k_pairMotion];
            }
        }

        /// Launches the appropriate sphere reduction against its own displacement references.
        void launchSphereDisplacementReduction(
            const SphereRelatedVerletStorage& verletNeighbors,
            const SphereStorage& spheres,
            const LevelSetParticleStorage* levelSetParticles,
            Real* squaredMaxima,
            cudaStream_t stream)
        {
            const auto spherePositions = spheres.device<PointMass::PositionField>();
            const auto sphereReferences = verletNeighbors.masterReferencePositions().device();
            const Vec3* levelSetPositions = nullptr;
            const Vec3* levelSetReferences = nullptr;
            std::size_t levelSetCount = 0;
            if (levelSetParticles != nullptr)
            {
                const auto positions = levelSetParticles->device<PointMass::PositionField>();
                levelSetPositions = positions.data_;
                levelSetReferences = verletNeighbors.slaveReferencePositions().device().data_;
                levelSetCount = positions.size_;
            }

            const auto reduceDisplacements = levelSetParticles != nullptr
                ? reduceSphereVerletDisplacementsKernel<true> : reduceSphereVerletDisplacementsKernel<false>;
            const int blockCount = computeBlockCount(static_cast<int>(std::max(spherePositions.size_, levelSetCount)));
            reduceDisplacements<<<blockCount, k_threadsPerBlock, 0, stream>>>(
                spherePositions.data_, sphereReferences.data_, levelSetPositions, levelSetReferences,
                spherePositions.size_, levelSetCount, reinterpret_cast<unsigned long long*>(squaredMaxima));
            throwOnCudaError(cudaGetLastError());
        }

        /// Reduces both pose references together. Scratch follows the six scalar search results.
        void launchLevelSetDisplacementReduction(
            const LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            Real* deviceDisplacementBounds,
            int blockCount,
            bool checkSurfaceNodes,
            cudaStream_t stream)
        {
            const auto nodeReferences = checkSurfaceNodes
                ? interactions.surfaceNodeNeighborReferencePoses().readOnlyDevice()
                : ReferencePoses::ConstDeviceView{ReferencePoses::DeviceView{}};
            auto* blockBounds =
                reinterpret_cast<LevelSetDisplacementBounds*>(deviceDisplacementBounds + k_displacementCount);
            reduceLevelSetDisplacementsKernel<<<blockCount, k_threadsPerBlock, 0, stream>>>(
                levelSetParticles.readOnlyDevice(), geometries.device(),
                interactions.particleNeighborReferencePoses().readOnlyDevice(),
                nodeReferences, blockBounds);
            throwOnCudaError(cudaGetLastError());
            finishLevelSetDisplacementsKernel<<<1, k_threadsPerBlock, 0, stream>>>(
                blockBounds, blockCount, deviceDisplacementBounds + k_levelSetLevelSetOffset);
            throwOnCudaError(cudaGetLastError());
        }

        /// Tests the displacement bound of one Verlet layer. Sphere reductions store two squared motions.
        /// Level-set reductions already account for rotations and report a single distance [m].
        FUNDEM_MATH_HD bool hasConsumedVerletSkin(const Real* bounds, int displacementOffset, Real verletSkin)
        {
            const Real displacement = displacementOffset < k_levelSetLevelSetOffset
                ? sqrt(bounds[displacementOffset]) + sqrt(bounds[displacementOffset + 1])
                : bounds[displacementOffset];
            return displacement >= verletSkin;
        }

        /// The six displacement bounds precede per-block partials for the two level-set reductions.
        std::size_t displacementWorkspaceBytes(int levelSetBlockCount)
        {
            return k_displacementCount * sizeof(Real) + levelSetBlockCount * sizeof(LevelSetDisplacementBounds);
        }

        /// Spheres use two atomic maxima per pair type. The level-set reduction also needs block scratch.
        Real* prepareDisplacementBounds(DEMStepGraph& graph, int levelSetBlockCount, cudaStream_t stream)
        {
            constexpr std::size_t k_resultBytes = k_displacementCount * sizeof(Real);
            const auto workspaceBytes = displacementWorkspaceBytes(levelSetBlockCount);
            auto* deviceBounds = static_cast<Real*>(graph.scanWorkspace(workspaceBytes));
            throwOnCudaError(cudaMemsetAsync(deviceBounds, 0, k_resultBytes, stream));
            return deviceBounds;
        }

        /// Reads displacement bounds only for standalone queries that explicitly return host cache validity.
        void downloadDisplacementBounds(
            Real* displacementBounds, const Real* deviceDisplacementBounds, cudaStream_t stream)
        {
            throwOnCudaError(cudaMemcpyAsync(
                displacementBounds, deviceDisplacementBounds, k_displacementCount * sizeof(Real),
                cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaStreamSynchronize(stream));
        }

        /// Sets all branch conditions once per replay. Node references also expire with their particle pairs.
        __global__ void decideVerletRebuildsKernel(
            int* firstSearch,
            const Real* displacementBounds,
            Real sphereSphereVerletSkin,
            Real sphereLevelSetVerletSkin,
            Real levelSetParticleVerletSkin,
            Real surfaceNodeVerletSkin,
            bool* rebuildRequired,
            bool directLevelSetQuery)
        {
            const bool isFirstSearch = *firstSearch != 0;
            *firstSearch = 0;
            const auto needsRebuild = [&](int displacementOffset, Real skin)
            {
                return skin > 0 &&
                    (isFirstSearch || hasConsumedVerletSkin(displacementBounds, displacementOffset, skin));
            };
            const bool spherePairs = needsRebuild(k_sphereSphereOffset, sphereSphereVerletSkin);
            const bool mixedPairs = needsRebuild(k_sphereLevelSetOffset, sphereLevelSetVerletSkin);
            const bool levelSetPairs = needsRebuild(
                k_levelSetLevelSetOffset + k_particlePairs, levelSetParticleVerletSkin);

            // A direct query always needs its spatial grid. Unrecorded phases have no executable to launch.
            rebuildRequired[static_cast<int>(Rebuild::SphereSpatialGrid)] = sphereSphereVerletSkin == 0 || spherePairs;
            rebuildRequired[static_cast<int>(Rebuild::LevelSetSpatialGrid)] =
                directLevelSetQuery || mixedPairs || levelSetPairs;
            rebuildRequired[static_cast<int>(Rebuild::SpherePairs)] = spherePairs;
            rebuildRequired[static_cast<int>(Rebuild::MixedPairs)] = mixedPairs;
            rebuildRequired[static_cast<int>(Rebuild::LevelSetPairs)] =
                levelSetParticleVerletSkin == 0 || levelSetPairs;
            rebuildRequired[static_cast<int>(Rebuild::SurfaceNodes)] =
                levelSetPairs || needsRebuild(k_levelSetLevelSetOffset + k_surfaceNodes, surfaceNodeVerletSkin);
        }
    } // namespace

    void reserveLevelSetSearchScratch(
        DEMStepGraph& graph,
        LevelSetInteractionStorage& interactions,
        bool useSurfaceNodeNeighbors,
        cudaStream_t stream)
    {
        auto& particleRanges = interactions.particleNeighborRanges();
        graph.reserveScan(particleRanges, stream);
        auto workspaceBytes = displacementWorkspaceBytes(computeBlockCount(static_cast<int>(particleRanges.size())));
        auto searchNodeCount = interactions.globalSurfaceNodes().deviceRowCount();
        if (useSurfaceNodeNeighbors)
        {
            auto& candidates = interactions.surfaceNodeNeighbors();
            graph.reserveScan(candidates.nodeNeighborRanges(), stream);
            graph.reserveScan(interactions.activeNodeContactBlockRanges(), stream);
            workspaceBytes = std::max(workspaceBytes, surfaceNodeSelectionWorkspaceBytes(searchNodeCount, stream));
            searchNodeCount = candidates.activeGlobalSurfaceNodeIndices().deviceRowCount();
        }
        else
        {
            graph.reserveScan(interactions.nodeContactRanges(), stream);
        }
        graph.reserveScratch(workspaceBytes,
            levelSetHitBytes(searchNodeCount, interactions.contactHistories().deviceRowCount(), 1));
    }

    void reserveSphereSearchScratch(
        DEMStepGraph& graph,
        SphereRelatedInteractionStorage& interactions,
        std::size_t levelSetTargetCount,
        bool useVerletNeighbors,
        cudaStream_t stream)
    {
        // Candidate and contact scans both have one row per sphere.
        graph.reserveScan(interactions.contactRanges(), stream);
        const auto sphereCount = interactions.contactRanges().deviceRowCount();
        const auto historyCapacity = interactions.contactHistories().deviceRowCount();
        std::size_t hitBytes = 0;
        if (levelSetTargetCount != 0)
        {
            hitBytes = levelSetHitBytes(sphereCount, historyCapacity,
                mixedHitSlots(sphereCount, levelSetTargetCount, historyCapacity));
        }
        else if (!useVerletNeighbors)
        {
            hitBytes = contactHitBytes(sphereCount, k_maxCachedSlavesPerSphere * sizeof(int));
        }
        graph.reserveScratch(displacementWorkspaceBytes(0), hitBytes);
    }

    int launchStandaloneSphereSearch(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        const std::function<void(DEMStepGraph&, cudaStream_t)>& recordSearch,
        SearchTable contactTable,
        cudaStream_t stream)
    {
        if (interactions.contactRanges().device().size_ == 0)
        {
            return 0;
        }
        const SearchTable neighborTable = contactTable == SearchTable::SphereContacts
            ? SearchTable::SphereNeighbors : SearchTable::MixedNeighbors;
        while (true)
        {
            DEMStepGraph graph(false);
            const auto recordQuery = [&](cudaStream_t searchStream)
            {
                recordSearch(graph, searchStream);
            };
            graph.launchSearch(recordQuery, stream);
            if (graph.finishSearch(stream))
            {
                return graph.contactCount();
            }
            const int neighborCount = graph.requiredRows(neighborTable);
            if (neighborCount > 0)
            {
                verletNeighbors.slaveParticleIndices().ensureRowsDevice(neighborCount, stream);
            }
            interactions.contacts().ensureRowsDevice(graph.requiredRows(contactTable), stream);
        }
    }

    void launchCheckSphereVerletNeighbors(
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage* levelSetParticles,
        Real particleVerletSkin,
        cudaStream_t stream)
    {
        const bool hasParticlePair = levelSetParticles
            ? spheres.size() > 0 && levelSetParticles->size() > 0
            : spheres.size() > 1;
        if (!hasParticlePair || particleVerletSkin <= 0 || !verletNeighbors.hasValidNeighbors())
        {
            return;
        }
        const int pairOffset = levelSetParticles ? k_sphereLevelSetOffset : k_sphereSphereOffset;
        DEMStepGraph graph(true);
        Real* deviceDisplacementBounds = nullptr;
        graph.launchSearch([&](cudaStream_t searchStream)
        {
            deviceDisplacementBounds = prepareDisplacementBounds(graph, 0, searchStream);
            launchSphereDisplacementReduction(
                verletNeighbors, spheres, levelSetParticles, deviceDisplacementBounds + pairOffset, searchStream);
        }, stream);
        Real displacementBounds[k_displacementCount];
        downloadDisplacementBounds(displacementBounds, deviceDisplacementBounds, stream);
        if (hasConsumedVerletSkin(displacementBounds, pairOffset, particleVerletSkin))
        {
            verletNeighbors.invalidateNeighbors();
        }
    }
} // namespace fundem::gpuSearch

namespace fundem
{
    void launchCheckContactVerletNeighbors(
        gpuSearch::DEMStepGraph& graph,
        SphereRelatedVerletStorage& sphereSphereVerletNeighbors,
        SphereRelatedVerletStorage& sphereLevelSetVerletNeighbors,
        LevelSetInteractionStorage& levelSetInteractions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        Real sphereSphereVerletSkin,
        Real sphereLevelSetVerletSkin,
        Real levelSetParticleVerletSkin,
        Real surfaceNodeVerletSkin,
        bool directLevelSetQuery)
    {
        using namespace gpuSearch;
        // The solver passes zero for ineligible pairs and for LS–LS searches assigned to the CPU.
        if (sphereSphereVerletSkin == 0 && sphereLevelSetVerletSkin == 0 && levelSetParticleVerletSkin == 0)
        {
            return;
        }
        graph.recordVerletCheck([&](cudaStream_t checkStream)
        {
            const int blockCount = levelSetParticleVerletSkin > 0
                ? computeBlockCount(static_cast<int>(levelSetParticles.size())) : 0;
            auto* deviceDisplacementBounds = prepareDisplacementBounds(graph, blockCount, checkStream);
            if (sphereSphereVerletSkin > 0)
            {
                launchSphereDisplacementReduction(
                    sphereSphereVerletNeighbors, spheres, nullptr,
                    deviceDisplacementBounds + k_sphereSphereOffset, checkStream);
            }
            if (sphereLevelSetVerletSkin > 0)
            {
                launchSphereDisplacementReduction(
                    sphereLevelSetVerletNeighbors, spheres, &levelSetParticles,
                    deviceDisplacementBounds + k_sphereLevelSetOffset, checkStream);
            }
            if (levelSetParticleVerletSkin > 0)
            {
                launchLevelSetDisplacementReduction(
                    levelSetInteractions, levelSetParticles, geometries,
                    deviceDisplacementBounds, blockCount, surfaceNodeVerletSkin > 0, checkStream);
            }

            decideVerletRebuildsKernel<<<1, 1, 0, checkStream>>>(
                graph.firstSearch(), deviceDisplacementBounds,
                sphereSphereVerletSkin, sphereLevelSetVerletSkin, levelSetParticleVerletSkin, surfaceNodeVerletSkin,
                graph.rebuildRequired(), directLevelSetQuery);
            throwOnCudaError(cudaGetLastError());
        });
    }

    void launchCheckLevelSetParticleVerletNeighbors(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin,
        cudaStream_t stream)
    {
        using namespace gpuSearch;
        if (particleVerletSkin <= 0 || levelSetParticles.size() < 2 || !interactions.hasValidParticleNeighborCache())
        {
            return;
        }
        const bool checkSurfaceNodes = surfaceNodeVerletSkin > 0 && interactions.hasValidSurfaceNodeNeighborCache();
        const int blockCount = computeBlockCount(static_cast<int>(levelSetParticles.size()));
        DEMStepGraph graph(true);
        Real* deviceDisplacementBounds = nullptr;
        graph.launchSearch([&](cudaStream_t searchStream)
        {
            deviceDisplacementBounds = prepareDisplacementBounds(graph, blockCount, searchStream);
            launchLevelSetDisplacementReduction(
                interactions, levelSetParticles, geometries,
                deviceDisplacementBounds, blockCount, checkSurfaceNodes, searchStream);
        }, stream);
        Real displacementBounds[k_displacementCount];
        downloadDisplacementBounds(displacementBounds, deviceDisplacementBounds, stream);
        if (hasConsumedVerletSkin(displacementBounds, k_levelSetLevelSetOffset + k_particlePairs, particleVerletSkin))
        {
            interactions.invalidateParticleNeighborCache();
        }
        else if (checkSurfaceNodes && hasConsumedVerletSkin(
                     displacementBounds, k_levelSetLevelSetOffset + k_surfaceNodes, surfaceNodeVerletSkin))
        {
            interactions.invalidateSurfaceNodeNeighborCache();
        }
    }
} // namespace fundem
