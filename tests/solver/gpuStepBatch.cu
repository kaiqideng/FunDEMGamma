/// @file gpuStepBatch.cu
#include "data/HostDeviceStorage.h"
#include "geometry/types/myLevelsetGeometry.h"
#include "solver/DEMSolver.h"

#include <cuda_runtime_api.h>

#include <cassert>
#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace
{
    using namespace fundem;

    constexpr int k_drivenSphereCount = 256;
    constexpr int k_freeSphereIndex = k_drivenSphereCount;
    constexpr int k_groupSize = 32;
    constexpr int k_trackedSlaveIndex = 9;
    constexpr int k_densePairCount = k_drivenSphereCount * (k_groupSize - 1) / 2;
    constexpr Real k_timeStep = 0.03125;
    constexpr Real k_slipSpeed = 0.125;
    constexpr std::size_t k_restartStep = 7;
    constexpr std::size_t k_finalStep = 10;
    constexpr std::size_t k_freeFlightStepCount = 513;

    /// One device observation per evaluation, retained until both runs have finished.
    class StepSample
    {
    public:
        int motionCount_{}; ///< Calls before search, including any unintended retries.
        int loadCount_{}; ///< Calls after force assembly.
        int contactCount_{}; ///< Sphere pairs this step.
        int previousContactCount_{}; ///< Sphere pairs captured before search.
        unsigned firstSphereSlaves_{}; ///< Bit i identifies sphere i as a slave of sphere zero.
        int mixedCount_{}; ///< Sphere contacts with the lower walls.
        int nodeCount_{}; ///< Contacts on the upper box.
        Real bondDamage_{}; ///< Irreversible damage carried through unloading.
        Vec3 slip_{}; ///< Sliding spring of the tracked pair as its contact row changes [m].
    };

    /// Forces contact growth during replay. The free sphere detects repeated integration.
    __global__ void prescribeCompressionKernel(
        DEMParticleMotionDevice<SphereStorage> spheres,
        DEMParticleMotionDevice<LevelSetParticleStorage> boxes,
        StepSample* samples,
        const std::size_t* evaluationStep)
    {
        const auto step = *evaluationStep;
        assert(step <= k_finalStep);
        const bool compressed = step == 3 || step == 4 || step == 6 || step >= 9;
        const int index = static_cast<int>(threadIdx.x);
        // Sphere zero has 1, 4, 8 or 31 slaves. Earlier rows appear ahead of the sliding pair (0, 9).
        const bool retainPair = index == k_trackedSlaveIndex && (step == 1 || step == 2 || step == 8);
        const bool joinFirstGroup = (step == 2 && index < 4) || (step == 8 && index < 8);
        const int groupOffset = compressed || retainPair || joinFirstGroup ? index % k_groupSize : 0;
        // The second group opens a bond to its first neighbor and unloads it after the growth step.
        const Real opening = step == 2 ? 0.25 : (step == 3 ? 0.5 : 0);
        const Real positionX = 2.0 * (index - groupOffset) + 1 + groupOffset / 64.0
            + (index / k_groupSize == 1 ? opening : 0);
        spheres.get<PointMass::PositionField>(index) = {positionX, 1, 1};
        spheres.get<PointMass::VelocityField>(index) = {0, index == k_trackedSlaveIndex ? k_slipSpeed : 0, 0};
        spheres.get<RigidBody::AngularVelocityField>(index) = {};
        if (index == 0)
        {
            ++samples[step].motionCount_;
            boxes.get<PointMass::PositionField>(0) = {1, 6, 1};
            boxes.get<PointMass::PositionField>(1) = {compressed ? 1.8671875 : 4, 6, 1};
            // Distinct penetrations expose a cached overlap assigned to the wrong wall.
            boxes.get<PointMass::PositionField>(2) = {1, compressed ? 1.9375 : 3, 1};
            boxes.get<PointMass::PositionField>(3) = {1, step == 4 || step >= 9 ? 1.875 : 3, 1};
            boxes.get<PointMass::PositionField>(4) = {1, step == 10 ? 1.8125 : 3, 1};
            // A second upper wall gives the same active nodes two hits, then both walls withdraw.
            boxes.get<PointMass::PositionField>(5) = {step == 4 || step == 10 ? 1.87109375 : 5, 6, 1};
            for (std::size_t box = 0; box < boxes.size_; ++box)
            {
                boxes.get<RigidBody::OrientationField>(box) = Quaternion::identity();
                boxes.get<PointMass::VelocityField>(box) = {};
                boxes.get<RigidBody::AngularVelocityField>(box) = {};
            }
        }
    }

    /// Reads the live device ranges without a host checkpoint and applies a time-dependent load to the free sphere.
    __global__ void sampleContactsKernel(
        StepSample* samples,
        Vec3* forces,
        const std::size_t* evaluationStep,
        const int* contactEnds,
        const int* previousEnds,
        const int* mixedEnds,
        const int* mixedSlaves,
        const Real* mixedOverlaps,
        const int* nodeEnd,
        const int* slaveIndices,
        const Vec3* slidingSprings,
        const Real* bondDamage)
    {
        const auto step = *evaluationStep;
        assert(step <= k_finalStep);
        auto& sample = samples[step];
        ++sample.loadCount_;
        sample.contactCount_ = contactEnds[k_freeSphereIndex];
        sample.previousContactCount_ = previousEnds[k_freeSphereIndex];
        sample.mixedCount_ = mixedEnds[k_freeSphereIndex];
        assert(mixedEnds[0] * k_groupSize == sample.mixedCount_);
        unsigned wallMask = 0;
        for (int row = 0; row < mixedEnds[0]; ++row)
        {
            const int wall = mixedSlaves[row];
            assert(wall >= 2 && wall < 2 + mixedEnds[0]);
            assert((wallMask & (1u << wall)) == 0);
            wallMask |= 1u << wall;
            assert(mixedOverlaps[row] == (wall - 1) / 16.0);
        }
        sample.nodeCount_ = *nodeEnd;
        sample.bondDamage_ = *bondDamage;
        for (int row = 0; row < contactEnds[0]; ++row)
        {
            const int slave = slaveIndices[row];
            assert(slave > 0 && slave < k_groupSize);
            assert((sample.firstSphereSlaves_ & (1u << slave)) == 0);
            sample.firstSphereSlaves_ |= 1u << slave;
            if (slave == k_trackedSlaveIndex)
            {
                sample.slip_ = slidingSprings[row];
            }
            else
            {
                assert(slidingSprings[row] == Vec3::zero());
            }
        }
        forces[k_freeSphereIndex].y += static_cast<Real>(step);
    }

    /// Runs the same observation kernels through explicit step callbacks and device graph recording.
    class BatchSolver final : public DEMSolver
    {
    public:
        /// Starts with eight separated groups, one moving box and five fixed walls.
        void configure() override
        {
            setExecutionGpu(0);
            setDomain({}, {514, 8, 2});
            setTimeStep(k_timeStep);
            setGravity({});
            setLevelSetParticleVerletSkin(0.75, 0.03125);
            setAnimationOutputIntervalSteps(4);
            samples_.upload(cudaStreamPerThread);

            ParticleMaterial material;
            material.setDensity(1000);
            material.setYoungModulus(20000);
            material.setPoissonRatio(0.25);
            add(material);

            LinearContactMaterial linear;
            linear.setParticleMaterialIndices(particleMaterials(), 0, 0);
            linear.setNormalStiffness(256);
            linear.setSlidingStiffness(64);
            linear.setSlidingFrictionCoefficient(1);
            linear.setStiffnessEnabled(true);
            add(linear);
            LevelSetContactMaterial levelSet;
            levelSet.setParticleMaterialIndices(particleMaterials(), 0, 0);
            levelSet.setNormalStiffnessPerUnitArea(256);
            add(levelSet);

            Sphere sphere;
            sphere.setRadiusAndParticleMaterialIndex(particleMaterials(), 0.5, 0);
            for (int index = 0; index <= k_freeSphereIndex; ++index)
            {
                sphere.setPosition({2.0 * index + 1, 1, 1});
                add(sphere);
            }

            BondMaterial adhesive;
            adhesive.setYoungModulus(4096);
            adhesive.setCohesion(8);
            adhesive.setTensileStrength(8);
            adhesive.setModeICriticalEnergy(8);
            adhesive.setModeIICriticalEnergy(8);
            adhesive.setFractureEnabled(true);
            adhesive.setStiffnessSofteningEnabled(true);
            add(adhesive);
            Bond bond;
            bond.setReferenceLength(64);
            bond.setStiffness(64, 0, 0, 0);
            bond.setBondMaterialIndexAndCrossSectionArea(adhesive, 0, 1);
            bond.setParticlePair(spheres(), {33, 1, 1}, -Vec3::unitX(), 0, k_groupSize);
            add(bond);

            levelset::BoxParticle master({0.75, 0.75, 0.75});
            master.setTargetSurfaceSpacing(1.0 / 64);
            master.buildLevelsetGrid(Real{0.125}, 5);
            levelset::BoxWall wall({1, 1, 1});
            wall.buildLevelsetGrid(Real{0.125}, 5);
            const int masterGeometry = add(master);
            const int wallGeometry = add(wall);
            for (int index = 0; index < 6; ++index)
            {
                LevelSetParticle box;
                box.setGeometryAndParticleMaterialIndices(
                    geometries(), particleMaterials(), index == 0 ? masterGeometry : wallGeometry, 0);
                box.setPosition({1.0 + 3 * index, 6, 1});
                add(box);
            }
        }

        /// Compares explicit step() with run() across output boundaries and a restart away from an output step.
        void check(const std::filesystem::path& output, Real skin, bool useBatch)
        {
            configure();
            setOutputDirectory(output.string());
            setSphereSphereVerletSkin(skin);
            setSphereLevelSetVerletSkin(skin);
            for (const auto target : {k_restartStep, k_finalStep})
            {
                addSteps(target - stepIndex());
                if (useBatch)
                {
                    const auto previousCaptureCount = motionCaptureCount_;
                    run();
                    // Frame boundaries and growth from 10 to 3968 contacts fit one graph recording.
                    assert(motionCaptureCount_ == previousCaptureCount + 1);
                }
                else
                {
                    initialize();
                    while (stepIndex() < target)
                    {
                        const auto nextStep = stepIndex() + 1;
                        step();
                        assert(stepIndex() == nextStep && time() == nextStep * k_timeStep);
                    }
                    finalize();
                }
                assert(stepIndex() == target && time() == target * k_timeStep);
                assert(state() == DEMSolverState::Configurating);
            }

            samples_.download(cudaStreamPerThread);
            constexpr int k_pairs[] = {0, 1, 10, k_densePairCount, k_densePairCount, 0, k_densePairCount,
                                       0, 36, k_densePairCount, k_densePairCount};
            constexpr int k_lowerWalls[] = {0, 0, 0, 1, 2, 0, 1, 0, 0, 2, 3};
            constexpr int k_upperWalls[] = {0, 0, 0, 1, 2, 0, 1, 0, 0, 1, 2};
            constexpr int k_slipSteps[] = {0, 1, 2, 3, 4, 0, 1, 0, 1, 2, 3};
            for (std::size_t step = 0; step <= k_finalStep; ++step)
            {
                const auto& sample = samples_.host(step);
                // Reinitialization evaluates the current loads again with a zero history interval.
                const int expectedCalls = step == k_restartStep ? 2 : 1;
                assert(sample.motionCount_ == expectedCalls && sample.loadCount_ == expectedCalls);
                assert(sample.contactCount_ == k_pairs[step]);
                const bool dense = k_pairs[step] == k_densePairCount;
                const int firstGroupSize = dense ? k_groupSize : (step == 2 ? 4 : (step == 8 ? 8 : 1));
                for (int slave = 1; slave < k_groupSize; ++slave)
                {
                    const bool expected = slave < firstGroupSize || (slave == k_trackedSlaveIndex && k_pairs[step]);
                    assert(((sample.firstSphereSlaves_ >> slave) & 1u) == expected);
                }
                assert(sample.mixedCount_ == k_lowerWalls[step] * k_groupSize);
                assert(sample.nodeCount_ == k_upperWalls[step] * 49 * 49);
                if (step != 0 && step != k_restartStep)
                {
                    assert(sample.previousContactCount_ == k_pairs[step - 1]);
                }
                const Vec3 expectedSlip{0, -k_slipSteps[step] * k_slipSpeed * k_timeStep, 0};
                assert(sample.slip_ == expectedSlip);
                // Onset opening 0.25 m, peak 0.5 m and failure 1 m give damage 2/3 from step three.
                assert(sample.bondDamage_ == (step >= 3 ? 2.0 / 3 : 0));
            }
#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
            if (useBatch)
            {
                const auto frames = output / "animation";
                assert(std::filesystem::is_regular_file(frames / "frame_step_000000000000.vtkhdf"));
                assert(std::filesystem::is_regular_file(frames / "frame_step_000000000004.vtkhdf"));
                assert(std::filesystem::is_regular_file(frames / "frame_step_000000000008.vtkhdf"));
                assert(!std::filesystem::exists(frames / "frame_step_000000000007.vtkhdf"));
                assert(!std::filesystem::exists(frames / "frame_step_000000000010.vtkhdf"));
            }
#endif
            // Each run evaluates the initial loads once. Growth must not trigger a host step.
            assert(hostEvaluations_ == (useBatch ? 2 : k_finalStep + 2));
        }

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        /// Reloads the final frame into a fresh solver. Its clock starts over but unloading cannot heal the bond.
        void checkRestart(const std::filesystem::path& directory)
        {
            setExecutionGpu(0);
            setOutputDirectory((directory / "restored").string());
            samples_.upload(cudaStreamPerThread);
            loadFastStart(directory / "batch/restart.fstart");
            assert(stepIndex() == 0 && time() == 0);
            addSteps(2);
            run();
            samples_.download(cudaStreamPerThread);
            assert(stepIndex() == 2 && time() == 2 * k_timeStep);
            assert(hostEvaluations_ == 1 && motionCaptureCount_ == 1);
            for (std::size_t step = 0; step <= 2; ++step)
            {
                const auto& sample = samples_.host(step);
                assert(sample.motionCount_ == 1 && sample.loadCount_ == 1);
                assert(sample.bondDamage_ == 2.0 / 3);
            }
        }
#endif

        /// Compares free flight after a time-dependent force and multiple contact table expansions.
        void checkFreeSphere(const BatchSolver& reference) const
        {
            const auto& actual = spheres().host(k_freeSphereIndex);
            const auto& expected = reference.spheres().host(k_freeSphereIndex);
            assert(actual.position() == expected.position());
            assert(actual.velocity() == expected.velocity());
            assert(actual.force() == expected.force());
            assert(actual.force().y == k_finalStep);
        }

    private:
        /// Launch the same prescribed motion during initialization, explicit steps and graph replay.
        void applyPrescribedMotionGpu(
            const DEMParticleMotionDevice<SphereStorage>& spheres,
            const DEMParticleMotionDevice<LevelSetParticleStorage>& boxes,
            const std::size_t* evaluationStep,
            cudaStream_t stream) override
        {
            cudaStreamCaptureStatus captureStatus;
            throwOnCudaError(cudaStreamIsCapturing(stream, &captureStatus));
            if (captureStatus == cudaStreamCaptureStatusActive)
            {
                ++motionCaptureCount_;
            }
            else
            {
                ++hostEvaluations_;
            }
            prescribeCompressionKernel<<<1, k_drivenSphereCount, 0, stream>>>(
                spheres, boxes, samples_.device().data_, evaluationStep);
            throwOnCudaError(cudaGetLastError());
        }

        /// Captures range and field pointers that must stay valid when the contact tables grow during replay.
        void applyExternalLoadsGpu(
            const DEMParticleStatesDevice<SphereStorage>& spheres,
            const DEMParticleStatesDevice<LevelSetParticleStorage>&,
            const SphereRelatedInteractionStorage& spherePairs,
            const SphereRelatedInteractionStorage& mixedPairs,
            const LevelSetInteractionStorage& nodePairs,
            const std::size_t* evaluationStep,
            cudaStream_t stream) override
        {
            const auto mixedEnds = mixedPairs.contactRanges().device<NeighborRange::EndOffsetField>();
            const auto nodeEnds = nodePairs.nodeContactRanges().device<NeighborRange::EndOffsetField>();
            sampleContactsKernel<<<1, 1, 0, stream>>>(
                samples_.device().data_, spheres.fieldData<PointMass::ForceField>(), evaluationStep,
                spherePairs.contactRanges().device<NeighborRange::EndOffsetField>().data_,
                spherePairs.contactHistoryRanges().device().data_,
                mixedEnds.data_,
                mixedPairs.contacts().device<Contact::SlaveParticleIndexField>().data_,
                mixedPairs.contacts().device<Contact::OverlapField>().data_,
                nodeEnds.data_ + nodeEnds.size_ - 1,
                spherePairs.contacts().device<Contact::SlaveParticleIndexField>().data_,
                spherePairs.contacts().device<SphereRelatedContact::SlidingSpringDeformationField>().data_,
                spherePairs.bonds().device<Bond::DamageFactorField>().data_);
            throwOnCudaError(cudaGetLastError());
        }

        HostDeviceStorage<StepSample> samples_{k_finalStep + 1}; ///< Observations across both runs.
        std::size_t hostEvaluations_{}; ///< Motion calls outside graph capture.
        std::size_t motionCaptureCount_{}; ///< Motion graph recordings, excluding explicit step callbacks.
    };

    constexpr std::size_t k_poolGrowthSteps = 6;

    /// Close one sliding pair, then all pairs. Leave y unconstrained to reveal a repeated drift on retry.
    __global__ void compressAllSpheresKernel(
        DEMParticleMotionDevice<SphereStorage> spheres,
        StepSample* samples,
        const std::size_t* evaluationStep)
    {
        const auto step = *evaluationStep;
        assert(step <= k_poolGrowthSteps);
        const int index = static_cast<int>(threadIdx.x);
        const bool compressed = (step == 1 && index == 1) || step == 2 || step == 3 || step == 5;
        auto& position = spheres.get<PointMass::PositionField>(index);
        position.x = compressed ? 1 + index / 512.0 : 1 + 2 * index;
        position.z = 1;
        spheres.get<PointMass::VelocityField>(index) = {0, 1, step != 0 && index == 1 ? k_slipSpeed : 0};
        spheres.get<RigidBody::AngularVelocityField>(index) = {};
        if (index == 0)
        {
            ++samples[step].motionCount_;
        }
    }

    /// Reads the current and previous contact totals and the spring for pair (0, 1) after growth.
    __global__ void samplePoolGrowthKernel(
        StepSample* samples,
        const std::size_t* evaluationStep,
        const int* contactEnds,
        const int* previousEnds,
        const int* slaveIndices,
        const Vec3* slidingSprings)
    {
        const auto step = *evaluationStep;
        assert(step <= k_poolGrowthSteps);
        auto& sample = samples[step];
        ++sample.loadCount_;
        sample.contactCount_ = contactEnds[k_drivenSphereCount - 1];
        sample.previousContactCount_ = previousEnds[k_drivenSphereCount - 1];
        for (int row = 0; row < contactEnds[0]; ++row)
        {
            if (slaveIndices[row] == 1)
            {
                sample.slip_ = slidingSprings[row];
            }
        }
    }

    /// Exceeds both the initial Verlet pool and the contact reservation with 32640 simultaneous contacts.
    class PoolGrowthSolver final : public DEMSolver
    {
    public:
        /// Starts with isolated spheres translating at the same speed along y.
        void configure() override
        {
            setExecutionGpu(0);
            setDomain({}, {512, 3, 3});
            setTimeStep(k_timeStep);
            setGravity({});
            setSphereSphereVerletSkin(0.25);
            setAnimationOutputIntervalSteps(k_poolGrowthSteps + 1);
            addSteps(k_poolGrowthSteps);
            samples_.upload(cudaStreamPerThread);

            ParticleMaterial material;
            material.setDensity(1000);
            material.setYoungModulus(20000);
            material.setPoissonRatio(0.25);
            add(material);
            LinearContactMaterial linear;
            linear.setParticleMaterialIndices(particleMaterials(), 0, 0);
            linear.setNormalStiffness(256);
            linear.setSlidingStiffness(64);
            linear.setSlidingFrictionCoefficient(1);
            linear.setStiffnessEnabled(true);
            add(linear);
            Sphere sphere;
            sphere.setRadiusAndParticleMaterialIndex(particleMaterials(), 0.5, 0);
            sphere.setVelocity(Vec3::unitY());
            for (int index = 0; index < k_drivenSphereCount; ++index)
            {
                sphere.setPosition({1 + 2.0 * index, 1, 1});
                add(sphere);
            }
        }

        /// Verify one drift and one force update per step, even across graph re-recording and separation.
        void check(const std::filesystem::path& output, bool interleaveSteps)
        {
            configure();
            setOutputDirectory(output.string());
            if (interleaveSteps)
            {
                initialize();
                advanceGpuSteps(3, [] { return false; });
                assert(stepIndex() == 3);
                // Reuse the search after growth without replaying its velocity update on an explicit step.
                step();
                assert(stepIndex() == 4);
                advanceGpuSteps(k_poolGrowthSteps);
                finalize();
            }
            else
            {
                run();
            }
            assert(motionCaptureCount_ > 1);
            assert(stepIndex() == k_poolGrowthSteps && time() == k_poolGrowthSteps * k_timeStep);
            assert(spheres().host(0).position().y == 1 + time());
            samples_.download(cudaStreamPerThread);
            constexpr int k_allPairs = k_drivenSphereCount * (k_drivenSphereCount - 1) / 2;
            constexpr int k_pairCounts[] = {0, 1, k_allPairs, k_allPairs, 0, k_allPairs, 0};
            constexpr int k_slipSteps[] = {0, 1, 2, 3, 0, 1, 0};
            for (std::size_t step = 0; step <= k_poolGrowthSteps; ++step)
            {
                const auto& sample = samples_.host(step);
                assert(sample.motionCount_ == 1 && sample.loadCount_ == 1);
                assert(sample.contactCount_ == k_pairCounts[step]);
                assert(sample.previousContactCount_ == (step == 0 ? 0 : k_pairCounts[step - 1]));
                const Vec3 expectedSlip{0, 0, -k_slipSteps[step] * k_slipSpeed * k_timeStep};
                assert(sample.slip_ == expectedSlip);
            }
        }

    private:
        /// Count graph recordings separately from executions of the prescribed motion.
        void applyPrescribedMotionGpu(
            const DEMParticleMotionDevice<SphereStorage>& spheres,
            const DEMParticleMotionDevice<LevelSetParticleStorage>&,
            const std::size_t* evaluationStep,
            cudaStream_t stream) override
        {
            cudaStreamCaptureStatus captureStatus;
            throwOnCudaError(cudaStreamIsCapturing(stream, &captureStatus));
            if (captureStatus == cudaStreamCaptureStatusActive)
            {
                ++motionCaptureCount_;
            }
            compressAllSpheresKernel<<<1, k_drivenSphereCount, 0, stream>>>(
                spheres, samples_.device().data_, evaluationStep);
            throwOnCudaError(cudaGetLastError());
        }

        /// Borrow the updated storage pointers at capture time and sample the device after each search.
        void applyExternalLoadsGpu(
            const DEMParticleStatesDevice<SphereStorage>&,
            const DEMParticleStatesDevice<LevelSetParticleStorage>&,
            const SphereRelatedInteractionStorage& spherePairs,
            const SphereRelatedInteractionStorage&,
            const LevelSetInteractionStorage&,
            const std::size_t* evaluationStep,
            cudaStream_t stream) override
        {
            samplePoolGrowthKernel<<<1, 1, 0, stream>>>(
                samples_.device().data_, evaluationStep,
                spherePairs.contactRanges().device<NeighborRange::EndOffsetField>().data_,
                spherePairs.contactHistoryRanges().device().data_,
                spherePairs.contacts().device<Contact::SlaveParticleIndexField>().data_,
                spherePairs.contacts().device<SphereRelatedContact::SlidingSpringDeformationField>().data_);
            throwOnCudaError(cudaGetLastError());
        }

        HostDeviceStorage<StepSample> samples_{k_poolGrowthSteps + 1}; ///< One observation per physical step.
        std::size_t motionCaptureCount_{}; ///< Number of recordings across automatic growth.
    };

    /// A device graph must evaluate each successive step exactly once in a long chain of tail launches.
    __global__ void verifyDeviceStepKernel(std::size_t* lastStep, const std::size_t* evaluationStep)
    {
        assert(cudaGetCurrentGraphExec() != nullptr);
        assert(*evaluationStep == *lastStep + 1);
        *lastStep = *evaluationStep;
    }

    /// Exercises a long chain with no searchable pairs after one explicit step.
    class FreeFlightSolver final : public DEMSolver
    {
    public:
        /// Selects a non-binary time step to check repeated additions across both stepping paths.
        void configure() override
        {
            setExecutionGpu(0);
            setTimeStep(0.001);
            setAnimationOutputIntervalSteps(k_freeFlightStepCount + 1);
            setGravity({});
            setDomain({}, {3, 3, 3});
            addSteps(k_freeFlightStepCount);
            ParticleMaterial material;
            material.setDensity(1000);
            material.setYoungModulus(20000);
            material.setPoissonRatio(0.25);
            add(material);
            Sphere sphere;
            sphere.setRadiusAndParticleMaterialIndex(particleMaterials(), 0.5, 0);
            sphere.setPosition({1, 1, 1});
            sphere.setVelocity(Vec3::unitX());
            add(sphere);
        }

        /// Requires an unrecoverable recording error to block later advancement and publication.
        void checkRecordingFailure(const std::filesystem::path& output)
        {
            configure();
            setOutputDirectory(output.string());
            failCapture_ = true;
            for (auto operation : {&FreeFlightSolver::run, &FreeFlightSolver::step, &FreeFlightSolver::finalize})
            {
                try
                {
                    (this->*operation)();
                    assert(false);
                }
                catch (const std::runtime_error& error)
                {
                    assert(std::string(error.what()) == "Injected GPU batch capture failure");
                }
                assert(stepIndex() == 0 && time() == 0);
                assert(!std::filesystem::exists(output / "restart.fstart"));
            }
        }

        /// Checks one explicit step followed by automatic advancement to the stopping step.
        void check(const std::filesystem::path& output)
        {
            configure();
            setOutputDirectory(output.string());
            initialize();
            step();
            finalize();
            assert(stepIndex() == 1 && time() == timeStep());
            assert(spheres().host(0).position().x == 1 + timeStep());
            lastDeviceStep_.host(0) = stepIndex();
            lastDeviceStep_.upload(cudaStreamPerThread);
            run();
            lastDeviceStep_.download(cudaStreamPerThread);
            assert(lastDeviceStep_.host(0) == k_freeFlightStepCount);
            Real expectedTime = 0;
            Real expectedPosition = 1;
            for (std::size_t index = 0; index < k_freeFlightStepCount; ++index)
            {
                expectedTime += timeStep();
                expectedPosition += timeStep();
            }
            assert(stepIndex() == k_freeFlightStepCount && time() == expectedTime);
            assert(spheres().host(0).position().x == expectedPosition);
        }

    private:
        /// Injects a recording failure or checks each step exclusively inside the device graph.
        void applyPrescribedMotionGpu(
            const DEMParticleMotionDevice<SphereStorage>&,
            const DEMParticleMotionDevice<LevelSetParticleStorage>&,
            const std::size_t* evaluationStep,
            cudaStream_t stream) override
        {
            cudaStreamCaptureStatus captureStatus;
            throwOnCudaError(cudaStreamIsCapturing(stream, &captureStatus));
            if (captureStatus == cudaStreamCaptureStatusNone)
            {
                return;
            }
            if (failCapture_)
            {
                throw std::runtime_error("Injected GPU batch capture failure");
            }
            verifyDeviceStepKernel<<<1, 1, 0, stream>>>(lastDeviceStep_.device().data_, evaluationStep);
            throwOnCudaError(cudaGetLastError());
        }

        HostDeviceStorage<std::size_t> lastDeviceStep_{1}; ///< Last step observed by the motion graph.
        bool failCapture_{}; ///< Inject an exception only in the failure test.
    };
}

/// Checks both direct and Verlet searches against explicit single stepping.
int main()
{
    const auto output = std::filesystem::temp_directory_path() /
        ("fundem-gpu-step-batch-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!std::filesystem::create_directory(output))
    {
        return 1;
    }
    FreeFlightSolver{}.checkRecordingFailure(output / "failed");
    FreeFlightSolver{}.check(output / "isolated");
    PoolGrowthSolver{}.check(output / "pool-growth", false);
    PoolGrowthSolver{}.check(output / "pool-growth-interleaved", true);
    for (Real skin : {0.0, 0.25})
    {
        const auto directory = output / (skin == 0 ? "direct" : "verlet");
        BatchSolver reference;
        BatchSolver batch;
        reference.check(directory / "single", skin, false);
        batch.check(directory / "batch", skin, true);
        batch.checkFreeSphere(reference);
    }
#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
    BatchSolver{}.checkRestart(output / "verlet");
#endif
    std::filesystem::remove_all(output);
}
