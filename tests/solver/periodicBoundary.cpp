/// @file periodicBoundary.cpp
#include "geometry/types/myLevelsetGeometry.h"
#include "solver/DEMSolver.h"

#if FUNDEMGAMMA_HAS_CUDA
#include "data/CudaStatus.h"
#include <cuda_runtime_api.h>
#endif

#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    using namespace fundem;
    namespace fs = std::filesystem;

    void require(bool condition, const std::string& message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    class TemporaryDirectory
    {
    public:
        TemporaryDirectory()
            : path_(fs::temp_directory_path() / ("fundemgamma-periodic-" +
                   std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
        {
            require(fs::create_directory(path_), "Could not create the periodic DEMSolver test directory.");
        }
        ~TemporaryDirectory()
        {
            std::error_code error;
            fs::remove_all(path_, error);
        }

        const fs::path path_;
    };

#if FUNDEMGAMMA_HAS_CUDA
    /// Reads the total from the current GPU scan on the stream supplied to the DEMSolver callback.
    int countDevice(const NeighborRangeStorage& ranges, cudaStream_t stream)
    {
        const auto ends = ranges.device<NeighborRange::EndOffsetField>();
        if (ends.size_ == 0)
        {
            return 0;
        }
        int count;
        throwOnCudaError(cudaMemcpyAsync(&count, ends.data_ + ends.size_ - 1, sizeof(count),
                                         cudaMemcpyDeviceToHost, stream));
        throwOnCudaError(cudaStreamSynchronize(stream));
        return count;
    }
#endif

    enum class Scene
    {
        MixedContacts, CoarseSpatialGrid, MovingWalls, SeparatingNodes, ApproachingSpheres,
        UnequalSpheres, UnequalLevelSets, ZeroSearchRadius
    };

    class PeriodicSolver final : public DEMSolver
    {
    public:
        PeriodicSolver(DEMExecutionMode mode, Scene scene, bool periodic, fs::path directory)
            : mode_(mode), scene_(scene), periodic_(periodic), length_(8.0), directory_(std::move(directory))
        {
            if (scene == Scene::ZeroSearchRadius)
            {
                length_ = 1;
            }
            else if (scene == Scene::CoarseSpatialGrid)
            {
                length_ = 2.0;
            }
            else if (scene == Scene::UnequalSpheres)
            {
                length_ = 0.7;
            }
            else if (scene == Scene::UnequalLevelSets)
            {
                length_ = 1.24;
            }
        }

        using DEMSolver::setSphereLevelSetVerletSkin;
        using DEMSolver::setSphereSphereVerletSkin;
        using DEMSolver::step;
        bool failNextInitialLoad_{false};

        /// Forces both shared-grid rebuild orders, including a stale device mapping during Hybrid search.
        void enableNeighborCaches()
        {
            const bool shortPeriod = scene_ == Scene::CoarseSpatialGrid || scene_ == Scene::UnequalSpheres;
            setSphereSphereVerletSkin(shortPeriod ? 0.01 : 0.08);
            setSphereLevelSetVerletSkin(0.08);
            setLevelSetParticleVerletSkin(1.e-5, 5.e-6);
        }

        void configure() override
        {
            configureExecution();
            const Real minimumX = periodic_ ? 0 : -0.5 * length_;
            const bool periodicZ = periodic_ && scene_ == Scene::MixedContacts;
            const Real minimumZ = periodicZ ? 0 : -2;
            setDomain({minimumX, -6, minimumZ}, {minimumX + length_, 6, minimumZ + 4});
            if (periodic_)
            {
                setPeriodicAxes(true, false, periodicZ);
            }
            setOutputDirectory(directory_.string());
            setTimeStep(0.0001);
            setGravity({});
            addSteps(2);

            ParticleMaterial material;
            material.setDensity(1000);
            material.setYoungModulus(20000);
            material.setPoissonRatio(0.25);
            add(material);
            LinearContactMaterial linear;
            linear.setParticleMaterialIndices(particleMaterials(), 0, 0);
            linear.setStiffnessEnabled(true);
            linear.setNormalStiffness(1000);
            linear.setSlidingStiffness(400);
            linear.setSlidingFrictionCoefficient(0.8);
            add(linear);

            if (scene_ == Scene::ZeroSearchRadius)
            {
                // An all-positive SDF with no surface nodes still represents a mobile particle.
                GeometryInput shape;
                shape.setGrid({-1, -1, -1}, {3, 3, 3}, 1);
                shape.setSignedDistances(std::vector<Real>(27, 2));
                shape.setVolume(1);
                shape.setUnitDensityInertiaTensor(Mat3::identity());
                addSphere({}, 0.6, {}, true);
                addLevelSet({}, static_cast<int>(add(shape)), {});
                require(geometries().geometry(0).searchBoundingRadius() == 0, "Expected zero SDF search radius.");
                return;
            }
            if (scene_ == Scene::CoarseSpatialGrid)
            {
                // L=2 gives the mobile level two x cells (diameter 0.75) and the fixed level one (1.2).
                // One mobile–fixed pair and one mobile–mobile pair straddle the x seam at separate y positions.
                addSphere({0.21, -1.6, 0}, 0.375, {});
                addSphere({-0.21, -1.6, 0}, 0.6, {}, true);
                addSphere({0.21, 1.6, 0}, 0.375, {});
                addSphere({-0.21, 1.6, 0}, 0.375, {});
                // These two neighbors would overlap if the open y faces were incorrectly identified.
                addSphere({0.15, -5.75, 0}, 0.375, {});
                addSphere({0.15, 5.75, 0}, 0.375, {});
                return;
            }

            if (scene_ == Scene::UnequalSpheres)
            {
                // Only the two distinct radii fit inside half a period, even with a small search buffer.
                addSphere({0.15, 0, 0}, 0.10, {});
                addSphere({-0.14, 0, 0}, 0.20, {});
                return;
            }
            if (scene_ == Scene::ApproachingSpheres)
            {
                // Equal largest displacements must count twice. One half-skin alone cannot reach this pair.
                addSphere({0.31, 0, 0}, 0.25, {-700, 0, 0});
                addSphere({-0.31, 0, 0}, 0.25, {700, 0, 0});
                return;
            }

            LevelSetContactMaterial nodeLaw;
            nodeLaw.setParticleMaterialIndices(particleMaterials(), 0, 0);
            nodeLaw.setNormalStiffnessPerUnitArea(1200);
            nodeLaw.setTangentialStiffnessPerUnitArea(400);
            nodeLaw.setTangentialFrictionCoefficient(0.8);
            add(nodeLaw);

            if (scene_ == Scene::UnequalLevelSets)
            {
                levelset::BoxParticle smallBox({0.2, 0.2, 0.2});
                levelset::BoxParticle largeBox({0.4, 0.4, 0.4});
                smallBox.setTargetSurfaceSpacing(0.05);
                largeBox.setTargetSurfaceSpacing(0.05);
                smallBox.buildLevelsetGrid(0.025, 3);
                largeBox.buildLevelsetGrid(0.025, 3);
                addLevelSet({0.09, 0.018, 0.011}, add(smallBox), {});
                addLevelSet({-0.19, 0, 0}, add(largeBox), {});
                return;
            }
            if (scene_ == Scene::MovingWalls)
            {
                // The second wall starts outside the buffered sphere and reaches it on step two.
                // Both walls have infinite mass, so there can be no level-set pair or sphere pair.
                addSphere({0.19, 0.08, 0.02}, 0.25, {0, 0.5, 0});
                levelset::BoxWall wall({0.5, 0.6, 0.6});
                wall.buildLevelsetGrid(0.0625, 5);
                const int wallIndex = add(wall);
                addLevelSet({-0.2, 0, -0.02}, wallIndex, {});
                addLevelSet({-1.31, 0, -0.02}, wallIndex, {6000, 0, 0});
                return;
            }
            if (scene_ == Scene::SeparatingNodes)
            {
                // A previously active node set must leave no stale count after the moving wall departs.
                levelset::BoxParticle box({0.4, 0.42, 0.38});
                box.setTargetSurfaceSpacing(0.025);
                box.buildLevelsetGrid(0.0625, 5);
                // A small patch exercises the compact scan before the active set becomes empty.
                levelset::BoxWall wall({0.5, 0.136, 0.118});
                wall.buildLevelsetGrid(0.0125, 5);
                addLevelSet({0.19, 0.115, 0.035}, add(box), {});
                addLevelSet({-0.2, 0.125, 0.045}, add(wall), {-12000, 0, 0});
                return;
            }

            // Distinct y bands isolate sphere–sphere, sphere–level-set and level-set–level-set contacts.
            addSphere({0.19, -3.9, 0.07}, 0.30, {0, 0.75, 0});
            addSphere({-0.19, -4.03, -0.02}, 0.30, {});
            addSphere({0.19, 0.08, 0.02}, 0.25, {0, 0.5, 0});

            levelset::BoxWall wall({0.5, 0.6, 0.6});
            wall.buildLevelsetGrid(0.0625, 5);
            const int wallId = add(wall);
            addLevelSet({-0.2, 0, -0.02}, wallId, {});
            levelset::BoxParticle box({0.4, 0.42, 0.38});
            box.setTargetSurfaceSpacing(0.1);
            box.buildLevelsetGrid(0.0625, 5);
            const int boxId = add(box);
            addLevelSet({0.19, 4.115, 0.035}, boxId, {0, 0.2, 0});
            addLevelSet({-0.2, 4, -0.02}, wallId, {});
        }

        void compareWith(const PeriodicSolver& ordinary) const
        {
            require(stepIndex() == 2 && ordinary.stepIndex() == 2, "DEMSolver did not finish both steps.");
            for (std::size_t step = 0; step < contactCounts_.size(); ++step)
            {
                const auto& counts = contactCounts_[step];
                const std::string label = "Contact counts at step " + std::to_string(step);
                const auto& expected = ordinary.contactCounts_[step];
                if (counts != expected)
                {
                    std::ostringstream message;
                    message << label << " (sphere–sphere, sphere–level-set, level-set–level-set): got "
                            << counts[0] << ", " << counts[1] << ", " << counts[2]
                            << ", expected " << expected[0] << ", " << expected[1] << ", " << expected[2];
                    throw std::runtime_error(message.str());
                }
                if (scene_ == Scene::CoarseSpatialGrid)
                {
                    require(counts == std::array<int, 3>{2, 0, 0}, label + " must contain exactly two sphere pairs.");
                }
                else if (scene_ == Scene::MovingWalls)
                {
                    require(counts == std::array<int, 3>{0, step == 2 ? 2 : 1, 0},
                            label + " missed a moving infinite-mass boundary.");
                }
                else if (scene_ == Scene::SeparatingNodes)
                {
                    require(counts[0] == 0 && counts[1] == 0 && (step == 0 ? counts[2] > 0 : counts[2] == 0),
                            label + " retained a stale node range after separation.");
                }
                else if (scene_ == Scene::UnequalSpheres)
                {
                    require(counts == std::array<int, 3>{1, 0, 0}, label + " must count one unequal sphere pair.");
                }
                else if (scene_ == Scene::UnequalLevelSets)
                {
                    require(counts[0] == 0 && counts[1] == 0 && counts[2] > 0,
                            label + " missed an unequal level-set pair.");
                }
                else if (scene_ == Scene::ApproachingSpheres)
                {
                    require(counts == std::array<int, 3>{step == 0 ? 0 : 1, 0, 0},
                            label + " missed a pair of equally fast spheres.");
                }
                else
                {
                    require(counts[0] == 1 && counts[1] == 1 && counts[2] > 0,
                            label + " must include a single sphere pair, a single mixed pair and level-set nodes.");
                }
            }
            for (std::size_t i = 0; i < sphereShifts_.size(); ++i)
            {
                compareBody(spheres().host(i), ordinary.spheres().host(i), sphereShifts_[i],
                            "sphere " + std::to_string(i));
            }
            for (std::size_t i = 0; i < levelSetShifts_.size(); ++i)
            {
                compareBody(levelSetParticles().host(i), ordinary.levelSetParticles().host(i), levelSetShifts_[i],
                            "level-set particle " + std::to_string(i));
            }
            if (scene_ == Scene::MixedContacts)
            {
                require(norm(spheres().host(0).torque()) > 1.e-6, "Sliding sphere pair produced no torque.");
                require(norm(levelSetParticles().host(0).torque()) > 1.e-6,
                        "Off-center sphere–box contact produced no wall torque.");
                require(norm(levelSetParticles().host(2).torque()) > 1.e-6,
                        "Off-center box pair produced no wall torque.");
            }
        }

        /// Checks that a continuation cannot change the active periodic axes.
        void checkLockedBoundary()
        {
            setPeriodicAxes(true, false, scene_ == Scene::MixedContacts);
            bool rejected = false;
            try
            {
                setPeriodicAxes(false, false, false);
            }
            catch (const std::logic_error&)
            {
                rejected = true;
            }
            require(rejected, "The periodic axes changed after the first successful initialization.");
        }

        /// Restores the boundary before the first initialization and retains the saved loads.
        void checkRestoredBoundary(const fs::path& checkpoint)
        {
            configureExecution();
            setOutputDirectory(directory_.string());
            loadFastStart(checkpoint);
            enableNeighborCaches();
            require(minimumBoundary() == Vec3{0, -6, 0} && maximumBoundary() == Vec3{length_, 6, 4},
                    "Loading a checkpoint did not restore the saved domain bounds.");
            require(stepIndex() == 0 && time() == 0, "Checkpoint import did not reset the solver clock.");
            const Vec3 force = spheres().host(0).force();
            require(norm(force) > 1e-6, "The periodic checkpoint did not save its contact load.");

            checkLockedBoundary();
            bool rejected = false;
            try
            {
                setDomain({0, -6, 0}, {length_ + 1, 6, 4});
            }
            catch (const std::logic_error&)
            {
                rejected = true;
            }
            require(rejected, "The restored periodic bounds changed before the first initialization.");
            setDomain({0, -7, 0}, {length_, 7, 4});

            addSteps(1);
            initialize();
            finalize();
            require(stepIndex() == 0 && time() == 0 &&
                        isNearlyEqual(spheres().host(0).force(), force, 0, 0),
                    "Initializing a restored solver changed its accepted clock or first half-kick loads.");
            checkLockedBoundary();
        }

    private:
        void configureExecution()
        {
            switch (mode_)
            {
            case DEMExecutionMode::Cpu: setExecutionCpu(2); break;
            case DEMExecutionMode::Gpu: setExecutionGpu(0); break;
            case DEMExecutionMode::Hybrid: setExecutionHybrid(2, 0); break;
            }
        }

        static void compareBody(
            const RigidBody& actual,
            const RigidBody& reference,
            const Vec3& shift,
            const std::string& name)
        {
            const auto check = [&](const Vec3& left, const Vec3& right, const char* quantity)
            {
                if (!isNearlyEqual(left, right, 1.e-9, 1.e-9))
                {
                    std::ostringstream message;
                    message.precision(16);
                    message << name << " " << quantity << " got (" << left.x << ", " << left.y << ", " << left.z
                            << "), expected (" << right.x << ", " << right.y << ", " << right.z << ')';
                    throw std::runtime_error(message.str());
                }
            };
            check(actual.position(), reference.position() + shift, "continuous position");
            check(actual.velocity(), reference.velocity(), "velocity");
            check(actual.angularVelocity(), reference.angularVelocity(), "angular velocity");
            check(actual.force(), reference.force(), "force");
            check(actual.torque(), reference.torque(), "torque");
        }

        /// Starts the two sides of every periodic pair several full boxes apart in the stored coordinates.
        Vec3 shiftPosition(Vec3& position) const
        {
            Vec3 shift;
            if (periodic_)
            {
                shift.x = position.x > 0 ? 2 * length_ : -length_;
                if (scene_ == Scene::MixedContacts)
                {
                    // The mixed pairs cross both x and z faces in the primary cell.
                    shift.z = position.z > 0 ? 8 : -4;
                }
            }
            position += shift;
            return shift;
        }

        void addSphere(Vec3 position, Real radius, const Vec3& velocity, bool fixed = false)
        {
            Sphere sphere;
            sphere.setRadiusAndParticleMaterialIndex(particleMaterials(), radius, 0);
            if (fixed)
            {
                sphere.setInfiniteMass();
            }
            sphereShifts_.push_back(shiftPosition(position));
            sphere.setPosition(position);
            sphere.setVelocity(velocity);
            add(sphere);
        }

        void addLevelSet(Vec3 position, int geometryId, const Vec3& velocity)
        {
            LevelSetParticle particle;
            particle.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryId, 0);
            levelSetShifts_.push_back(shiftPosition(position));
            particle.setPosition(position);
            particle.setVelocity(velocity);
            add(particle);
        }

        /// Fails once after search has populated the ranges, then records the retried run as usual.
        void recordContactCounts(const std::array<int, 3>& counts, std::size_t step)
        {
            if (failNextInitialLoad_ && step == 0)
            {
                failNextInitialLoad_ = false;
                throw std::runtime_error("Injected initial load failure.");
            }
            contactCounts_.at(step) = counts;
        }

        void applyExternalLoadsCpu(
            const DEMParticleStatesHost<Sphere>&, const DEMParticleStatesHost<LevelSetParticle>&,
            const SphereRelatedInteractionStorage& ss, const SphereRelatedInteractionStorage& sl,
            const LevelSetInteractionStorage& ll, std::size_t step) override
        {
            recordContactCounts({ss.contactCount(), sl.contactCount(), ll.contactCount()}, step);
        }

#if FUNDEMGAMMA_HAS_CUDA
        void applyExternalLoadsGpu(
            const DEMParticleStatesDevice<SphereStorage>&, const DEMParticleStatesDevice<LevelSetParticleStorage>&,
            const SphereRelatedInteractionStorage& ss, const SphereRelatedInteractionStorage& sl,
            const LevelSetInteractionStorage& ll, const std::size_t*, cudaStream_t stream) override
        {
            // The checkpoint-only run captures a graph. Host observations belong to the explicit steps.
            cudaStreamCaptureStatus captureStatus;
            throwOnCudaError(cudaStreamIsCapturing(stream, &captureStatus));
            if (captureStatus == cudaStreamCaptureStatusNone)
            {
                recordContactCounts({countDevice(ss.contactRanges(), stream), countDevice(sl.contactRanges(), stream),
                                     countDevice(ll.nodeContactRanges(), stream)}, stepIndex());
            }
        }

        void applyExternalLoadsHybrid(
            const DEMParticleStatesDevice<SphereStorage>&, const DEMParticleStatesHost<LevelSetParticle>&,
            const SphereRelatedInteractionStorage& ss, const SphereRelatedInteractionStorage& sl,
            const LevelSetInteractionStorage::ConstHostView& ll, std::size_t step, cudaStream_t stream) override
        {
            recordContactCounts({countDevice(ss.contactRanges(), stream), countDevice(sl.contactRanges(), stream),
                                       ll.contactCount()}, step);
        }
#endif

        DEMExecutionMode mode_;
        Scene scene_;
        bool periodic_;
        Real length_;
        fs::path directory_;
        std::vector<Vec3> sphereShifts_, levelSetShifts_;
        std::array<std::array<int, 3>, 3> contactCounts_{};
    };
} // namespace

int main(int argc, char** argv)
{
    try
    {
        require(argc == 2, "Select a DEMSolver backend (cpu, gpu, hybrid).");
        const std::string_view backend(argv[1]);
        require(backend == "cpu" || backend == "gpu" || backend == "hybrid", "Unknown DEMSolver backend.");
        const DEMExecutionMode mode = backend == "cpu" ? DEMExecutionMode::Cpu :
            (backend == "gpu" ? DEMExecutionMode::Gpu : DEMExecutionMode::Hybrid);
        const TemporaryDirectory temporary;
        PeriodicSolver zeroRadius(mode, Scene::ZeroSearchRadius, true, temporary.path_ / "zero-radius");
        zeroRadius.configure();
        bool reachRejected = false;
        try
        {
            zeroRadius.initialize();
        }
        catch (const std::invalid_argument& error)
        {
            reachRejected = std::string_view(error.what()).find("half the period") != std::string_view::npos;
        }
        require(reachRejected, "A zero-radius mobile level set must still include the fixed sphere in the reach.");
        for (const Scene scene : {Scene::MixedContacts, Scene::CoarseSpatialGrid, Scene::MovingWalls,
                                  Scene::SeparatingNodes, Scene::ApproachingSpheres,
                                  Scene::UnequalSpheres, Scene::UnequalLevelSets})
        {
            const auto label = std::to_string(static_cast<int>(scene));
            PeriodicSolver ordinary(mode, scene, false, temporary.path_ / label / "ordinary");
            PeriodicSolver periodic(mode, scene, true, temporary.path_ / label / "periodic");
            PeriodicSolver cached(mode, scene, true, temporary.path_ / label / "cached");
            ordinary.configure();
            periodic.configure();
            cached.configure();
            cached.enableNeighborCaches();
            // Contact counts at both steps are observed on the host.
            for (auto* solver : {&ordinary, &periodic, &cached})
            {
                solver->initialize();
                solver->step();
                solver->step();
                solver->finalize();
            }
            periodic.compareWith(ordinary);
            cached.compareWith(ordinary);
            if (scene == Scene::UnequalSpheres)
            {
                PeriodicSolver oversized(mode, scene, true, temporary.path_ / label / "oversized");
                oversized.configure();
                oversized.setSphereSphereVerletSkin(0.06);
                bool rejected = false;
                try
                {
                    oversized.initialize();
                }
                catch (const std::invalid_argument&)
                {
                    rejected = true;
                }
                require(rejected, "A real sphere pair plus its buffer exceeded half the period.");
            }
            if (scene == Scene::MixedContacts)
            {
                PeriodicSolver retry(mode, scene, true, temporary.path_ / label / "retry");
                retry.configure();
                retry.enableNeighborCaches();
                retry.failNextInitialLoad_ = true;
                bool failedAsRequested = false;
                try
                {
                    retry.initialize();
                }
                catch (const std::runtime_error& error)
                {
                    failedAsRequested = std::string_view(error.what()) == "Injected initial load failure.";
                }
                require(failedAsRequested, "The initial callback exception was lost.");
                retry.initialize();
                retry.step();
                retry.step();
                retry.finalize();
                retry.compareWith(ordinary);

                // Only run() publishes the final checkpoint.
                const auto archiveDirectory = temporary.path_ / label / "archive_source";
                PeriodicSolver archiveSource(mode, scene, true, archiveDirectory);
                archiveSource.configure();
                archiveSource.run();
                const auto checkpoint = archiveDirectory / "checkpoint/restart.fstart";
                if (fs::is_regular_file(checkpoint))
                {
                    PeriodicSolver restored(mode, scene, true, temporary.path_ / label / "restored");
                    restored.checkRestoredBoundary(checkpoint);
                }
                periodic.checkLockedBoundary();

                PeriodicSolver oversized(mode, scene, true, temporary.path_ / label / "oversized");
                oversized.configure();
                bool rejected = false;
                try
                {
                    oversized.setSphereLevelSetVerletSkin(-0.01);
                }
                catch (const std::invalid_argument&)
                {
                    rejected = true;
                }
                require(rejected, "The mixed search accepted a negative skin.");
                oversized.setSphereLevelSetVerletSkin(2);
                rejected = false;
                try
                {
                    oversized.initialize();
                }
                catch (const std::invalid_argument&)
                {
                    rejected = true;
                }
                require(rejected, "The mixed search buffer exceeded half the period.");
            }
        }
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "Periodic DEMSolver test failed: %s\n", error.what());
        return 1;
    }
}
