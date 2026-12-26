/// @file contactSearchGrowth.cpp
#include "data/CudaStatus.h"
#include "geometry/types/myLevelsetGeometry.h"
#include "solver/DEMSolver.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    using namespace fundem;

    // The compressed groups exceed both initial GPU reservations (contacts and Verlet candidates).
    constexpr int k_sphereCount = 768;
    constexpr int k_groupSize = 32;
    constexpr int k_denseContactCount = k_sphereCount * (k_groupSize - 1) / 2;
    constexpr Real k_timeStep = 0.03125;
    constexpr Real k_slipSpeed = 0.125;

    // One pair survives the large growth. After separation, the same pair must start with no spring.
    constexpr int k_contactCounts[] = {0, 1, k_denseContactCount, k_denseContactCount, 0, k_denseContactCount, 0};
    // A lateral shift excludes 17 of the leading face's 49 rows. The last diagonal shift retains one corner.
    constexpr int k_nodeCounts[] = {0, 49 * 49, 32 * 49, 49 * 49, 0, 49 * 49, 1};
    // The last sphere in every group is fixed, so it can contact the mobile box but not either fixed wall.
    constexpr int k_mobileSpheresPerGroup = k_groupSize - 1;
    constexpr int k_mixedCounts[] = {
        0, 0, k_mobileSpheresPerGroup, k_mobileSpheresPerGroup, 0, k_mobileSpheresPerGroup, 0};
    constexpr int k_slipSteps[] = {0, 1, 2, 3, 0, 1, 0};
    constexpr std::size_t k_evaluations = std::size(k_contactCounts);

    /// Drives the GPU sphere search through empty, sparse and dense steps in both supported GPU modes.
    class ContactGrowthSolver final : public DEMSolver
    {
    public:
        /// Selects whether to use the Hybrid solver and whether to retain sphere neighbors.
        ContactGrowthSolver(bool hybrid, Real skin) : hybrid_(hybrid), skin_(skin)
        {
        }

        /// Initializes separate spheres. At full density each of 24 independent groups forms all 496 pairs.
        void configure() override
        {
            if (hybrid_)
            {
                setExecutionHybrid(2, 0);
            }
            else
            {
                setExecutionGpu(0);
            }
            setDomain({}, {2 * k_sphereCount, 8, 2});
            setTimeStep(k_timeStep);
            setGravity({});
            setSphereSphereVerletSkin(skin_);
            setSphereLevelSetVerletSkin(0);
            setLevelSetParticleVerletSkin(0.75, 0.03125);
            setAnimationOutputIntervalSteps(k_evaluations);
            addSteps(k_evaluations - 1);

            ParticleMaterial material;
            material.setDensity(1000);
            material.setYoungModulus(20000);
            material.setPoissonRatio(0.25);
            add(material);

            LinearContactMaterial contactMaterial;
            contactMaterial.setParticleMaterialIndices(particleMaterials(), 0, 0);
            contactMaterial.setNormalStiffness(256);
            contactMaterial.setSlidingStiffness(64);
            contactMaterial.setSlidingFrictionCoefficient(1);
            contactMaterial.setStiffnessEnabled(true);
            add(contactMaterial);

            for (int index = 0; index < k_sphereCount; ++index)
            {
                Sphere sphere;
                sphere.setRadiusAndParticleMaterialIndex(particleMaterials(), 0.5, 0);
                if (index % k_groupSize == k_mobileSpheresPerGroup)
                {
                    sphere.setInfiniteMass();
                }
                sphere.setPosition({2.0 * index + 1, 1, 1});
                add(sphere);
            }
            LevelSetContactMaterial nodeMaterial;
            nodeMaterial.setParticleMaterialIndices(particleMaterials(), 0, 0);
            nodeMaterial.setNormalStiffnessPerUnitArea(256);
            add(nodeMaterial);
            levelset::BoxParticle master({0.75, 0.75, 0.75});
            master.setTargetSurfaceSpacing(1.0 / 64);
            master.buildLevelsetGrid(Real{0.125}, 5);
            levelset::BoxWall wall({1, 1, 1});
            wall.buildLevelsetGrid(Real{0.125}, 5);
            const int masterGeometry = add(master);
            const int wallGeometry = add(wall);
            setBoxPositions(0);
            for (std::size_t index = 0; index < boxPositions_.size(); ++index)
            {
                LevelSetParticle box;
                box.setGeometryAndParticleMaterialIndices(
                    geometries(), particleMaterials(), index == 0 ? masterGeometry : wallGeometry, 0);
                box.setPosition(boxPositions_[index]);
                add(box);
            }
        }

        /// Confirms one motion and load callback per evaluation, even when search storage grows.
        void check(const std::filesystem::path& output)
        {
            configure();
            setOutputDirectory(output.string());
            // This fixture changes poses and inspects contact rows on the host at every evaluation.
            initialize();
            while (stepIndex() < totalSteps())
            {
                step();
            }
            finalize();
            assert(motionCalls_ == k_evaluations && loadCalls_ == k_evaluations);
        }

    private:
        /// Moves the LS wall inside the particle skin but outside the node skin. The other wall touches only spheres.
        void setBoxPositions(std::size_t evaluationStep)
        {
            boxPositions_[0] = {1, 6, 1};
            boxPositions_[1] = k_nodeCounts[evaluationStep] == 1
                ? Vec3{1.8671875, 6.8671875, 1.8671875}
                : Vec3{k_nodeCounts[evaluationStep] ? 1.8671875 : 4, evaluationStep == 2 ? 6.3828125 : 6, 1};
            boxPositions_[2] = {1, k_mixedCounts[evaluationStep] ? 1.9375 : 3, 1};
        }

        /// Prescribes the same box poses on the Hybrid host as in GPU mode.
        void applyPrescribedMotionCpu(
            const DEMParticleMotionHost<Sphere>&,
            const DEMParticleMotionHost<LevelSetParticle>& boxes,
            std::size_t evaluationStep) override
        {
            setBoxPositions(evaluationStep);
            for (std::size_t index = 0; index < boxes.size_; ++index)
            {
                boxes[index].position_ = boxPositions_[index];
                boxes[index].orientation_ = Quaternion::identity();
                boxes[index].velocity_ = {};
                boxes[index].angularVelocity_ = {};
            }
        }

        /// Forces a large displacement before search, while prescribing a constant slip for pair (0, 1).
        void applyPrescribedMotionGpu(
            const DEMParticleMotionDevice<SphereStorage>& spheres,
            const DEMParticleMotionDevice<LevelSetParticleStorage>& boxes,
            const std::size_t* evaluationStepDevice,
            cudaStream_t stream) override
        {
            std::size_t evaluationStep;
            throwOnCudaError(cudaMemcpyAsync(&evaluationStep, evaluationStepDevice,
                sizeof(evaluationStep), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaStreamSynchronize(stream));
            assert(evaluationStep == motionCalls_ && evaluationStep < k_evaluations);
            ++motionCalls_;
            for (int index = 0; index < k_sphereCount; ++index)
            {
                const bool compressed = k_contactCounts[evaluationStep] == k_denseContactCount ||
                    (k_contactCounts[evaluationStep] == 1 && index == 1);
                const int groupOffset = compressed ? index % k_groupSize : 0;
                positions_[index] = {2.0 * (index - groupOffset) + 1 + groupOffset / 64.0, 1, 1};
            }
            velocities_[1] = {0, k_slipSpeed, 0};
            const auto bytes = k_sphereCount * sizeof(Vec3);
            throwOnCudaError(cudaMemcpyAsync(spheres.fieldData<PointMass::PositionField>(),
                positions_.data(), bytes, cudaMemcpyHostToDevice, stream));
            throwOnCudaError(cudaMemcpyAsync(spheres.fieldData<PointMass::VelocityField>(),
                velocities_.data(), bytes, cudaMemcpyHostToDevice, stream));
            throwOnCudaError(cudaMemsetAsync(spheres.fieldData<RigidBody::AngularVelocityField>(), 0, bytes, stream));
            if (!hybrid_)
            {
                setBoxPositions(evaluationStep);
                throwOnCudaError(cudaMemcpyAsync(boxes.fieldData<PointMass::PositionField>(), boxPositions_.data(),
                    sizeof(boxPositions_), cudaMemcpyHostToDevice, stream));
                throwOnCudaError(cudaMemcpyAsync(boxes.fieldData<RigidBody::OrientationField>(), boxOrientations_.data(),
                    sizeof(boxOrientations_), cudaMemcpyHostToDevice, stream));
                throwOnCudaError(cudaMemsetAsync(
                    boxes.fieldData<PointMass::VelocityField>(), 0, sizeof(boxPositions_), stream));
                throwOnCudaError(cudaMemsetAsync(
                    boxes.fieldData<RigidBody::AngularVelocityField>(), 0, sizeof(boxPositions_), stream));
            }
        }

        /// Checks the full pair set, the preceding prefix and the accumulated slip of the retained pair.
        void applyExternalLoadsGpu(
            const DEMParticleStatesDevice<SphereStorage>& spheres,
            const DEMParticleStatesDevice<LevelSetParticleStorage>&,
            const SphereRelatedInteractionStorage& interactions,
            const SphereRelatedInteractionStorage& mixed,
            const LevelSetInteractionStorage& nodes,
            const std::size_t* evaluationStepDevice,
            cudaStream_t stream) override
        {
            std::size_t evaluationStep;
            throwOnCudaError(cudaMemcpyAsync(&evaluationStep, evaluationStepDevice,
                sizeof(evaluationStep), cudaMemcpyDeviceToHost, stream));
            std::array<int, k_sphereCount> ends{};
            int previousCount = 0;
            Vec3 firstForce{};
            int mixedCount = 0;
            int nodeCount = 0;
            std::vector<int> nodeCounts, nodeEnds;
            const auto mixedEnds = mixed.contactRanges().device<NeighborRange::EndOffsetField>();
            throwOnCudaError(cudaMemcpyAsync(&mixedCount, mixedEnds.data_ + mixedEnds.size_ - 1,
                sizeof(int), cudaMemcpyDeviceToHost, stream));
            if (hybrid_)
            {
                nodeCount = nodes.contactCount();
            }
            else
            {
                const auto nodeRanges = nodes.nodeContactRanges().device<
                    NeighborRange::CountField, NeighborRange::EndOffsetField>();
                nodeCounts.resize(nodeRanges.size_);
                nodeEnds.resize(nodeRanges.size_);
                throwOnCudaError(cudaMemcpyAsync(nodeCounts.data(), nodeRanges.fieldData<NeighborRange::CountField>(),
                    nodeCounts.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
                throwOnCudaError(cudaMemcpyAsync(nodeEnds.data(), nodeRanges.fieldData<NeighborRange::EndOffsetField>(),
                    nodeEnds.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
            }
            const auto ranges = interactions.contactRanges().device<NeighborRange::EndOffsetField>();
            const auto previousEnds = interactions.contactHistoryRanges().device();
            assert(ranges.size_ == k_sphereCount && previousEnds.size_ == k_sphereCount);
            throwOnCudaError(cudaMemcpyAsync(ends.data(), ranges.fieldData<NeighborRange::EndOffsetField>(),
                sizeof(ends), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaMemcpyAsync(&previousCount, previousEnds.data_ + k_sphereCount - 1,
                sizeof(int), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaMemcpyAsync(&firstForce, spheres.fieldData<PointMass::ForceField>(),
                sizeof(Vec3), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaStreamSynchronize(stream));
            assert(evaluationStep == loadCalls_ && evaluationStep < k_evaluations);
            ++loadCalls_;
            if (evaluationStep == 0)
            {
                // Guard against a relaxed startup reservation silently bypassing the recapture path.
                assert(interactions.contacts().deviceRowCount() < k_denseContactCount);
                constexpr int k_fixedSphereCount = k_sphereCount / k_groupSize;
                constexpr int k_maximumMixedPairs = k_sphereCount * 3 - k_fixedSphereCount * 2;
                assert(mixed.contacts().deviceRowCount() == k_maximumMixedPairs);
                if (!hybrid_)
                {
                    // The single mobile box can own one pair per fixed wall.
                    assert(nodes.particleNeighbors().deviceRowCount() == 2);
                }
            }
            // Validate every gap as well as the last offset as retained node capacity outgrows occupancy.
            for (std::size_t node = 0; node < nodeCounts.size(); ++node)
            {
                assert(nodeCounts[node] == 0 || nodeCounts[node] == 1);
                nodeCount += nodeCounts[node];
                assert(nodeEnds[node] == nodeCount);
            }
            assert(mixedCount == k_mixedCounts[evaluationStep]);
            assert(nodeCount == k_nodeCounts[evaluationStep]);
            assert(ends.back() == k_contactCounts[evaluationStep]);
            assert(previousCount == (evaluationStep == 0 ? 0 : k_contactCounts[evaluationStep - 1]));
            if (ends.back() == 0)
            {
                assert(firstForce == Vec3::zero());
                return;
            }

            const auto contacts = interactions.contacts().device<Contact::MasterParticleIndexField,
                Contact::SlaveParticleIndexField, SphereRelatedContact::SlidingSpringDeformationField>();
            assert(contacts.size_ >= static_cast<std::size_t>(ends.back()));
            assert(ends.front() > 0 && ends.front() <= k_groupSize - 1);
            std::vector<int> masters(ends.back());
            std::vector<int> slaves(ends.back());
            std::vector<Vec3> firstSprings(ends.front());
            throwOnCudaError(cudaMemcpyAsync(masters.data(), contacts.fieldData<Contact::MasterParticleIndexField>(),
                masters.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaMemcpyAsync(slaves.data(), contacts.fieldData<Contact::SlaveParticleIndexField>(),
                slaves.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaMemcpyAsync(firstSprings.data(),
                contacts.fieldData<SphereRelatedContact::SlidingSpringDeformationField>(),
                firstSprings.size() * sizeof(Vec3), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaStreamSynchronize(stream));

            const Vec3 expectedSlip{0, -k_slipSteps[evaluationStep] * k_slipSpeed * k_timeStep, 0};
            for (int row = 0; row < ends.front(); ++row)
            {
                assert(firstSprings[row] == (slaves[row] == 1 ? expectedSlip : Vec3::zero()));
            }
            int begin = 0;
            for (int master = 0; master < k_sphereCount; ++master)
            {
                const int expected = ends.back() == 1 ? (master == 0) : k_groupSize - 1 - master % k_groupSize;
                assert(ends[master] == begin + expected);
                std::sort(slaves.begin() + begin, slaves.begin() + ends[master]);
                for (int offset = 0; offset < expected; ++offset)
                {
                    assert(masters[begin + offset] == master && slaves[begin + offset] == master + 1 + offset);
                }
                begin = ends[master];
            }
            assert(firstForce.x < 0);
        }

        bool hybrid_;
        Real skin_;
        std::size_t motionCalls_{0};
        std::size_t loadCalls_{0};
        std::array<Vec3, 3> boxPositions_{};
        std::array<Quaternion, 3> boxOrientations_{};
        std::array<Vec3, k_sphereCount> positions_{};
        std::array<Vec3, k_sphereCount> velocities_{};
    };
}

int main(int argc, char** argv)
{
    assert(argc == 2);
    const bool hybrid = std::string_view(argv[1]) == "hybrid";
    const auto output = std::filesystem::temp_directory_path() /
        ("fundem-contact-growth-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!std::filesystem::create_directory(output))
    {
        return 1;
    }
    ContactGrowthSolver(hybrid, 0.25).check(output / "verlet");
    ContactGrowthSolver(hybrid, 0).check(output / "direct");
    std::filesystem::remove_all(output);
}
