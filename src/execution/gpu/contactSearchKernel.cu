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
            const auto& [leftMaster, leftSlave, leftPair] = left;
            const auto& [rightMaster, rightSlave, rightPair] = right;
            return {detail::max(leftMaster, rightMaster), detail::max(leftSlave, rightSlave),
                    mergeLevelSetPairDisplacementBounds(
                        leftMaster, leftSlave, leftPair, rightMaster, rightSlave, rightPair)};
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

        // Each search contributes two scalars to a single device-to-host transfer.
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

        /// Disabled and invalid caches need no device views. In Hybrid mode the LS references stay on the CPU.
        void launchCheckVerletNeighbors(
            SphereRelatedVerletStorage* sphereSphereVerletNeighbors,
            SphereRelatedVerletStorage* sphereLevelSetVerletNeighbors,
            LevelSetInteractionStorage* levelSetInteractions,
            const SphereStorage* spheres,
            const LevelSetParticleStorage* levelSetParticles,
            const GeometryStorage* geometries,
            Real sphereSphereVerletSkin,
            Real sphereLevelSetVerletSkin,
            Real levelSetParticleVerletSkin,
            Real surfaceNodeVerletSkin,
            cudaStream_t stream)
        {
            const bool checkSphereSphere = sphereSphereVerletSkin > 0 &&
                sphereSphereVerletNeighbors->hasValidNeighbors() &&
                spheres->size() > 1;
            const bool checkSphereLevelSet = sphereLevelSetVerletSkin > 0 &&
                sphereLevelSetVerletNeighbors->hasValidNeighbors() &&
                spheres->size() > 0 && levelSetParticles->size() > 0;
            const bool checkParticles = levelSetParticleVerletSkin > 0 &&
                levelSetInteractions->hasValidParticleNeighborCache() && levelSetParticles->size() > 1;
            if (!checkSphereSphere && !checkSphereLevelSet && !checkParticles)
            {
                return;
            }
            const bool checkNodes = checkParticles && surfaceNodeVerletSkin > 0 &&
                levelSetInteractions->hasValidSurfaceNodeNeighborCache();
            const int blockCount = checkParticles ? computeBlockCount(static_cast<int>(levelSetParticles->size())) : 0;
            Real displacementBounds[k_displacementCount]{};
            const auto displacementBuffer = allocateVerletSearchBufferDevice(
                sizeof(displacementBounds) + blockCount * sizeof(LevelSetDisplacementBounds), stream);
            auto* deviceDisplacementBounds = static_cast<Real*>(displacementBuffer.get());
            throwOnCudaError(cudaMemsetAsync(deviceDisplacementBounds, 0, sizeof(displacementBounds), stream));
            if (checkSphereSphere)
            {
                launchSphereDisplacementReduction(*sphereSphereVerletNeighbors,
                                                  *spheres,
                                                  nullptr,
                                                  deviceDisplacementBounds + k_sphereSphereOffset,
                                                  stream);
            }
            if (checkSphereLevelSet)
            {
                launchSphereDisplacementReduction(
                    *sphereLevelSetVerletNeighbors, *spheres,
                    levelSetParticles, deviceDisplacementBounds + k_sphereLevelSetOffset, stream);
            }
            if (checkParticles)
            {
                const auto nodeReferences = checkNodes
                    ? levelSetInteractions->surfaceNodeNeighborReferencePoses().readOnlyDevice()
                    : ReferencePoses::ConstDeviceView{ReferencePoses::DeviceView{}};
                auto* blockBounds =
                    reinterpret_cast<LevelSetDisplacementBounds*>(deviceDisplacementBounds + k_displacementCount);
                reduceLevelSetDisplacementsKernel<<<blockCount, k_threadsPerBlock, 0, stream>>>(
                    levelSetParticles->readOnlyDevice(), geometries->device(),
                    levelSetInteractions->particleNeighborReferencePoses().readOnlyDevice(),
                    nodeReferences, blockBounds);
                throwOnCudaError(cudaGetLastError());
                finishLevelSetDisplacementsKernel<<<1, k_threadsPerBlock, 0, stream>>>(
                    blockBounds, blockCount, deviceDisplacementBounds + k_levelSetLevelSetOffset);
                throwOnCudaError(cudaGetLastError());
            }

            throwOnCudaError(cudaMemcpyAsync(displacementBounds,
                                             deviceDisplacementBounds,
                                             sizeof(displacementBounds),
                                             cudaMemcpyDeviceToHost,
                                             stream));
            throwOnCudaError(cudaStreamSynchronize(stream));
            const auto spherePairDisplacement = [&](int pairDisplacementOffset)
            {
                return std::sqrt(displacementBounds[pairDisplacementOffset]) +
                       std::sqrt(displacementBounds[pairDisplacementOffset + 1]);
            };
            if (checkSphereSphere && spherePairDisplacement(k_sphereSphereOffset) >= sphereSphereVerletSkin)
            {
                sphereSphereVerletNeighbors->invalidateNeighbors();
            }
            if (checkSphereLevelSet && spherePairDisplacement(k_sphereLevelSetOffset) >= sphereLevelSetVerletSkin)
            {
                sphereLevelSetVerletNeighbors->invalidateNeighbors();
            }
            if (checkParticles &&
                displacementBounds[k_levelSetLevelSetOffset + k_particlePairs] >= levelSetParticleVerletSkin)
            {
                levelSetInteractions->invalidateParticleNeighborCache();
            }
            else if (checkNodes &&
                     displacementBounds[k_levelSetLevelSetOffset + k_surfaceNodes] >= surfaceNodeVerletSkin)
            {
                levelSetInteractions->invalidateSurfaceNodeNeighborCache();
            }
        }
    } // namespace

    void launchCheckSphereVerletNeighbors(
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage* levelSetParticles,
        Real particleVerletSkin,
        cudaStream_t stream)
    {
        const bool isMixedPair = levelSetParticles != nullptr;
        launchCheckVerletNeighbors(
            &verletNeighbors, &verletNeighbors, nullptr, &spheres, levelSetParticles, nullptr,
            isMixedPair ? 0 : particleVerletSkin, isMixedPair ? particleVerletSkin : 0, 0, 0, stream);
    }

    int launchCountAndFillSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereContactPass& launchContactPass,
        cudaStream_t stream)
    {
        auto& contactRangeStorage = interactions.contactRanges();
        const auto contactRanges = contactRangeStorage.device();
        const auto contactHistoryRanges = interactions.contactHistoryRanges().readOnlyDevice();
        if (contactRanges.size_ == 0)
        {
            return interactions.downloadContactCount(stream);
        }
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
} // namespace fundem::gpuSearch

namespace fundem
{
    void launchCheckContactVerletNeighbors(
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
        cudaStream_t stream)
    {
        gpuSearch::launchCheckVerletNeighbors(
            &sphereSphereVerletNeighbors, &sphereLevelSetVerletNeighbors, &levelSetInteractions,
            &spheres, &levelSetParticles, &geometries,
            sphereSphereVerletSkin, sphereLevelSetVerletSkin,
            levelSetParticleVerletSkin, surfaceNodeVerletSkin, stream);
    }

    void launchCheckLevelSetParticleVerletNeighbors(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin,
        cudaStream_t stream)
    {
        gpuSearch::launchCheckVerletNeighbors(
            nullptr, nullptr, &interactions, nullptr, &levelSetParticles, &geometries,
            0, 0, particleVerletSkin, surfaceNodeVerletSkin, stream);
    }
} // namespace fundem
