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
            : path(fs::temp_directory_path() / ("fundemgamma-periodic-" +
                   std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
        {
            require(fs::create_directory(path), "Could not create the periodic DEMSolver test directory.");
        }
        ~TemporaryDirectory()
        {
            std::error_code error;
            fs::remove_all(path, error);
        }

        const fs::path path;
    };

#if FUNDEMGAMMA_HAS_CUDA
    /// Reads the total from the current GPU scan on the stream supplied to the DEMSolver callback.
    int countDevice(const NeighborRangeStorage& ranges, cudaStream_t stream)
    {
        const auto ends = ranges.device<NeighborRange::EndOffsetField>();
        if (ends.size == 0)
        {
            return 0;
        }
        int count;
        throwOnCudaError(cudaMemcpyAsync(&count, ends.data + ends.size - 1, sizeof(count),
                                         cudaMemcpyDeviceToHost, stream));
        throwOnCudaError(cudaStreamSynchronize(stream));
        return count;
    }
#endif

    enum class Scene
    {
        MixedContacts, CoarseGrid
    };

    class PeriodicSolver final : public DEMSolver
    {
    public:
        PeriodicSolver(DEMExecutionMode mode, Scene scene, bool periodic, fs::path directory)
            : mode_(mode), scene_(scene), periodic_(periodic), length_(scene == Scene::CoarseGrid ? 2.0 : 8.0),
              directory_(std::move(directory))
        {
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

            if (scene_ == Scene::CoarseGrid)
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

            LevelSetContactMaterial nodeLaw;
            nodeLaw.setParticleMaterialIndices(particleMaterials(), 0, 0);
            nodeLaw.setNormalStiffnessPerUnitArea(1200);
            nodeLaw.setTangentialStiffnessPerUnitArea(400);
            nodeLaw.setTangentialFrictionCoefficient(0.8);
            add(nodeLaw);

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
                if (scene_ == Scene::CoarseGrid)
                {
                    require(counts == std::array<int, 3>{2, 0, 0}, label + " must contain exactly two sphere pairs.");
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

        void applyExternalLoadsCpu(
            const DEMParticleStatesHost<Sphere>&, const DEMParticleStatesHost<LevelSetParticle>&,
            const SphereRelatedInteractionStorage& ss, const SphereRelatedInteractionStorage& sl,
            const LevelSetInteractionStorage& ll, std::size_t step) override
        {
            contactCounts_.at(step) = {ss.contactCount(), sl.contactCount(), ll.contactCount()};
        }

#if FUNDEMGAMMA_HAS_CUDA
        void applyExternalLoadsGpu(
            const DEMParticleStatesDevice<SphereStorage>&, const DEMParticleStatesDevice<LevelSetParticleStorage>&,
            const SphereRelatedInteractionStorage& ss, const SphereRelatedInteractionStorage& sl,
            const LevelSetInteractionStorage& ll, std::size_t step, cudaStream_t stream) override
        {
            contactCounts_.at(step) = {countDevice(ss.contactRanges(), stream), countDevice(sl.contactRanges(), stream),
                                       countDevice(ll.nodeContactRanges(), stream)};
        }

        void applyExternalLoadsHybrid(
            const DEMParticleStatesDevice<SphereStorage>&, const DEMParticleStatesHost<LevelSetParticle>&,
            const SphereRelatedInteractionStorage& ss, const SphereRelatedInteractionStorage& sl,
            const LevelSetInteractionStorage::ConstHostView& ll, std::size_t step, cudaStream_t stream) override
        {
            contactCounts_.at(step) = {countDevice(ss.contactRanges(), stream), countDevice(sl.contactRanges(), stream),
                                       ll.contactCount()};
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
        for (const Scene scene : {Scene::MixedContacts, Scene::CoarseGrid})
        {
            const char* label = scene == Scene::MixedContacts ? "mixed" : "coarse";
            PeriodicSolver ordinary(mode, scene, false, temporary.path / label / "ordinary");
            ordinary.configure();
            ordinary.run();
            PeriodicSolver periodic(mode, scene, true, temporary.path / label / "periodic");
            periodic.configure();
            periodic.run();
            periodic.compareWith(ordinary);
            if (scene == Scene::MixedContacts)
            {
                const auto checkpoint = temporary.path / label / "periodic" / "restart.fstart";
                if (fs::is_regular_file(checkpoint))
                {
                    PeriodicSolver restored(mode, scene, true, temporary.path / label / "restored");
                    restored.checkRestoredBoundary(checkpoint);
                }
                periodic.checkLockedBoundary();
            }
        }
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "Periodic DEMSolver test failed: %s\n", error.what());
        return 1;
    }
}
