/// @file periodicContactHistory.cpp
#include "geometry/types/myLevelsetGeometry.h"
#include "solver/DEMSolver.h"

#if FUNDEMGAMMA_HAS_CUDA
#include "data/CudaStatus.h"
#include <cuda_runtime_api.h>
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace
{
    using namespace fundem;
    namespace fs = std::filesystem;

    constexpr Real k_timeStep = 0.0625;
    constexpr std::size_t k_steps = 5;
    constexpr std::size_t k_seamCrossingStep = 2;

    /// Fails the current DEMSolver regression with the supplied diagnostic.
    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    /// Provides an isolated output location for one invocation of the test.
    class TemporaryDirectory
    {
    public:
        TemporaryDirectory()
            : path_(fs::temp_directory_path() /
                  ("fundemgamma-periodic-history-" + std::to_string(
                      std::chrono::steady_clock::now().time_since_epoch().count())))
        {
            require(fs::create_directory(path_), "Could not create the periodic history test directory.");
        }

        ~TemporaryDirectory()
        {
            std::error_code error;
            fs::remove_all(path_, error);
        }

        const fs::path path_;
    };

    /// Clears the loads after observing the spring so both particles keep their prescribed initial velocities.
    /// @tparam t_particle Particle type present in the host callback.
    template <class t_particle>
    void clearLoads(const DEMParticleStatesHost<t_particle>& states)
    {
        for (std::size_t row = 0; row < states.size_; ++row)
        {
            const auto state = states[row];
            state.force_ = {};
            state.torque_ = {};
        }
    }

#if FUNDEMGAMMA_HAS_CUDA
    /// Clears the GPU loads without touching the stored contact or motion fields.
    /// @tparam t_particleStorage Particle storage type present in the device callback.
    template <class t_particleStorage>
    void clearLoads(const DEMParticleStatesDevice<t_particleStorage>& states, cudaStream_t stream)
    {
        if (states.size_ != 0)
        {
            throwOnCudaError(cudaMemsetAsync(
                states.template fieldData<PointMass::ForceField>(), 0, states.size_ * sizeof(Vec3), stream));
            throwOnCudaError(cudaMemsetAsync(
                states.template fieldData<RigidBody::TorqueField>(), 0, states.size_ * sizeof(Vec3), stream));
        }
    }

    /// Reads the first and exclusive end row for one active master on the supplied stream.
    std::pair<int, int> readContactRange(
        const NeighborRangeStorage& ranges, std::size_t masterIndex, cudaStream_t stream)
    {
        const auto view = ranges.device<NeighborRange::CountField, NeighborRange::EndOffsetField>();
        int count = 0;
        int end = 0;
        throwOnCudaError(cudaMemcpyAsync(
            &count, view.fieldData<NeighborRange::CountField>() + masterIndex, sizeof(count),
            cudaMemcpyDeviceToHost, stream));
        throwOnCudaError(cudaMemcpyAsync(
            &end, view.fieldData<NeighborRange::EndOffsetField>() + masterIndex, sizeof(end),
            cudaMemcpyDeviceToHost, stream));
        throwOnCudaError(cudaStreamSynchronize(stream));
        return {end - count, end};
    }

    /// Reads only the particle indices and spring for the selected device contact.
    /// @tparam t_springField Stored sliding or tangential spring field.
    /// @tparam t_contactStorage Backing device contact table.
    template <class t_springField, class t_contactStorage>
    Vec3 readSpringDevice(const t_contactStorage& contacts, int row, cudaStream_t stream)
    {
        const auto view = contacts.template device<
            Contact::MasterParticleIndexField, Contact::SlaveParticleIndexField, t_springField>();
        int master = -1;
        int slave = -1;
        Vec3 spring;
        throwOnCudaError(cudaMemcpyAsync(
            &master, view.template fieldData<Contact::MasterParticleIndexField>() + row, sizeof(master),
            cudaMemcpyDeviceToHost, stream));
        throwOnCudaError(cudaMemcpyAsync(
            &slave, view.template fieldData<Contact::SlaveParticleIndexField>() + row, sizeof(slave),
            cudaMemcpyDeviceToHost, stream));
        throwOnCudaError(cudaMemcpyAsync(
            &spring, view.template fieldData<t_springField>() + row, sizeof(spring), cudaMemcpyDeviceToHost, stream));
        throwOnCudaError(cudaStreamSynchronize(stream));
        require(master == 0 && slave == 1, "Periodic contact changed its original particle indices.");
        return spring;
    }
#endif

    struct LevelSetParticleVerletSkins
    {
        Real particle_;
        Real surfaceNode_;
    };

    /// Runs an overlapping pair with constant slip while the periodic master crosses an x face.
    class HistorySolver final : public DEMSolver
    {
    public:
        HistorySolver(
            fs::path outputDirectory,
            DEMExecutionMode mode,
            bool periodic,
            bool useLevelSets,
            std::optional<LevelSetParticleVerletSkins> verletSkins = std::nullopt,
            Real sphereSkin = 0)
            : outputDirectory_(std::move(outputDirectory)), mode_(mode), periodic_(periodic),
              useLevelSets_(useLevelSets), verletSkins_(verletSkins), sphereSkin_(sphereSkin)
        {
        }

        using DEMSolver::addSteps;
        using DEMSolver::setDomain;
        using DEMSolver::step;
        using DEMSolver::stepIndex;
        using DEMSolver::time;

        /// Creates identical pairs in the periodic and ordinary domains, up to whole-box translations.
        void configure() override
        {
            switch (mode_)
            {
            case DEMExecutionMode::Cpu:
                setExecutionCpu(2);
                break;
            case DEMExecutionMode::Gpu:
                setExecutionGpu(0);
                break;
            case DEMExecutionMode::Hybrid:
                setExecutionHybrid(2, 0);
                break;
            }
            setDomain({}, {8, 8, 8});
            setPeriodicAxes(periodic_, false, false);
            setOutputDirectory(outputDirectory_.string());
            setGravity({});
            setTimeStep(k_timeStep);
            setSphereSphereVerletSkin(sphereSkin_);
            if (verletSkins_)
            {
                setLevelSetParticleVerletSkin(verletSkins_->particle_, verletSkins_->surfaceNode_);
            }
            addSteps(k_steps);

            ParticleMaterial material;
            material.setDensity(1000);
            material.setYoungModulus(20000);
            material.setPoissonRatio(0.25);
            add(material);

            const Vec3 masterPosition{periodic_ ? 7.75 : 2.0, 4, 4};
            const Vec3 slavePosition{periodic_ ? -7.625 : 2.625, 4, 4};
            const Vec3 masterVelocity{2, 0, 0};
            const Vec3 slaveVelocity{2, 0.125, 0};
            if (useLevelSets_)
            {
                LevelSetContactMaterial law;
                law.setParticleMaterialIndices(particleMaterials(), 0, 0);
                law.setNormalStiffnessPerUnitArea(256);
                law.setTangentialStiffnessPerUnitArea(64);
                law.setTangentialFrictionCoefficient(1);
                add(law);

                levelset::BoxParticle cube({0.75, 0.75, 0.75});
                cube.setTargetSurfaceSpacing(0.375);
                cube.buildLevelsetGrid(Real{0.125});
                const int geometryIndex = static_cast<int>(add(cube));
                const auto geometrySurfaceNodeCount = geometries().surfaceNodeCount(geometryIndex);
                for (std::size_t localSurfaceNodeIndex = 0; localSurfaceNodeIndex < geometrySurfaceNodeCount;
                     ++localSurfaceNodeIndex)
                {
                    const Vec3 position =
                        geometries().surfaceNode(geometryIndex, localSurfaceNodeIndex).localPosition();
                    if (norm(position - Vec3{0.375, 0, 0}) < 1e-12)
                    {
                        masterSurfaceNode_ = localSurfaceNodeIndex;
                        break;
                    }
                }
                require(masterSurfaceNode_ < geometrySurfaceNodeCount, "Could not find the master face center.");
                LevelSetParticle master;
                master.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex, 0);
                master.setPosition(masterPosition);
                master.setVelocity(masterVelocity);
                add(master);
                LevelSetParticle slave;
                slave.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex, 0);
                slave.setPosition(slavePosition);
                slave.setVelocity(slaveVelocity);
                add(slave);
            }
            else
            {
                LinearContactMaterial law;
                law.setParticleMaterialIndices(particleMaterials(), 0, 0);
                law.setNormalStiffness(256);
                law.setSlidingStiffness(64);
                law.setSlidingFrictionCoefficient(1);
                law.setStiffnessEnabled(true);
                add(law);

                Sphere master;
                master.setRadiusAndParticleMaterialIndex(particleMaterials(), 0.375, 0);
                master.setPosition(masterPosition);
                master.setVelocity(masterVelocity);
                add(master);
                Sphere slave;
                slave.setRadiusAndParticleMaterialIndex(particleMaterials(), 0.375, 0);
                slave.setPosition(slavePosition);
                slave.setVelocity(slaveVelocity);
                add(slave);
            }
        }

        /// Returns the spring recorded after force assembly at each evaluation step.
        const std::vector<Vec3>& springs() const noexcept
        {
            return springs_;
        }

        /// Returns the master's continuous x position after the completed run.
        Real finalMasterX() const
        {
            return useLevelSets_ ? levelSetParticles().host(0).position().x : spheres().host(0).position().x;
        }

    protected:
        /// Records host springs after force assembly and before their history is captured.
        void applyExternalLoadsCpu(
            const DEMParticleStatesHost<Sphere>& sphereStates,
            const DEMParticleStatesHost<LevelSetParticle>& levelSetParticleStates,
            const SphereRelatedInteractionStorage& sphereSphereInteractions,
            const SphereRelatedInteractionStorage&,
            const LevelSetInteractionStorage& levelSetLevelSetInteractions,
            std::size_t evaluationStep) override
        {
            if (useLevelSets_)
            {
                checkVerletCaches(levelSetLevelSetInteractions);
                recordNodeSpringHost(levelSetLevelSetInteractions.viewHost(), evaluationStep);
            }
            else
            {
                require(sphereSphereInteractions.contactCount() == 1, "Expected exactly one host sphere contact.");
                const auto& contact = sphereSphereInteractions.contacts().host(0);
                require(contact.masterParticleIndex() == 0 && contact.slaveParticleIndex() == 1,
                        "Periodic contact changed its original particle indices.");
                record(contact.slidingSpringDeformation(), evaluationStep);
            }
            clearLoads(sphereStates);
            clearLoads(levelSetParticleStates);
        }

#if FUNDEMGAMMA_HAS_CUDA
        /// Records the relevant device spring on the stream that assembled its force.
        void applyExternalLoadsGpu(
            const DEMParticleStatesDevice<SphereStorage>& sphereStates,
            const DEMParticleStatesDevice<LevelSetParticleStorage>& levelSetParticleStates,
            const SphereRelatedInteractionStorage& sphereSphereInteractions,
            const SphereRelatedInteractionStorage&,
            const LevelSetInteractionStorage& levelSetLevelSetInteractions,
            const std::size_t*,
            cudaStream_t stream) override
        {
            const auto evaluationStep = stepIndex();
            if (useLevelSets_)
            {
                checkVerletCaches(levelSetLevelSetInteractions);
                const auto [first, end] =
                    readContactRange(levelSetLevelSetInteractions.nodeContactRanges(), masterSurfaceNode_, stream);
                require(end - first == 1, "Expected exactly one device contact at the master face center.");
                record(readSpringDevice<LevelSetContact::TangentialSpringDeformationField>(
                           levelSetLevelSetInteractions.contacts(), first, stream),
                       evaluationStep);
            }
            else
            {
                recordSphereSpringDevice(sphereSphereInteractions, evaluationStep, stream);
            }
            clearLoads(sphereStates, stream);
            clearLoads(levelSetParticleStates, stream);
        }

        /// Reads device sphere contacts and host level-set contacts from the Hybrid backend.
        void applyExternalLoadsHybrid(
            const DEMParticleStatesDevice<SphereStorage>& sphereStates,
            const DEMParticleStatesHost<LevelSetParticle>& levelSetParticleStates,
            const SphereRelatedInteractionStorage& sphereSphereInteractions,
            const SphereRelatedInteractionStorage&,
            const LevelSetInteractionStorage::ConstHostView& levelSetLevelSetInteractions,
            std::size_t evaluationStep,
            cudaStream_t stream) override
        {
            if (useLevelSets_)
            {
                recordNodeSpringHost(levelSetLevelSetInteractions, evaluationStep);
            }
            else
            {
                recordSphereSpringDevice(sphereSphereInteractions, evaluationStep, stream);
            }
            clearLoads(sphereStates, stream);
            clearLoads(levelSetParticleStates);
        }
#endif

    private:
        /// Checks that this fixture uses the requested caches after force evaluation.
        void checkVerletCaches(const LevelSetInteractionStorage& interactions) const
        {
            const bool usesParticleCache = !verletSkins_ || verletSkins_->particle_ > 0;
            const bool usesSurfaceNodeCache = !verletSkins_ || verletSkins_->surfaceNode_ > 0;
            require(interactions.hasValidParticleNeighborCache() == usesParticleCache,
                    "The level-set particle neighbor cache did not match the requested skin.");
            require(interactions.hasValidSurfaceNodeNeighborCache() == usesSurfaceNodeCache,
                    "The surface-node neighbor cache did not match the requested skin.");
        }

        /// Records the spring at the completed step, including an evaluation after reconfiguration.
        void record(const Vec3& spring, std::size_t evaluationStep)
        {
            if (!springs_.empty() && evaluationStep == springs_.size() - 1)
            {
                springs_.back() = spring;
                return;
            }
            require(evaluationStep == springs_.size(), "Unexpected contact evaluation step.");
            springs_.push_back(spring);
        }

        /// Observes the level-set node at the center of the facing master surface.
        void recordNodeSpringHost(
            const LevelSetInteractionStorage::ConstHostView& interactions, std::size_t evaluationStep)
        {
            const auto& range = interactions.nodeContactRanges().host(masterSurfaceNode_);
            require(range.count() == 1, "Expected exactly one host contact at the master face center.");
            const auto& contact = interactions.contacts().host(range.endOffset() - 1);
            require(contact.masterParticleIndex() == 0 && contact.slaveParticleIndex() == 1 &&
                        contact.globalSurfaceNodeIndex() == static_cast<int>(masterSurfaceNode_),
                    "Periodic node contact changed its original particle or surface-node indices.");
            record(contact.tangentialSpringDeformation(), evaluationStep);
        }

#if FUNDEMGAMMA_HAS_CUDA
        /// Verifies that the device search produced one contact from master 0 to slave 1.
        void recordSphereSpringDevice(
            const SphereRelatedInteractionStorage& interactions, std::size_t evaluationStep, cudaStream_t stream)
        {
            const auto [first, end] = readContactRange(interactions.contactRanges(), 1, stream);
            require(first == 1 && end == 1, "Expected one device sphere contact owned by the first particle.");
            record(readSpringDevice<SphereRelatedContact::SlidingSpringDeformationField>(
                       interactions.contacts(), 0, stream),
                   evaluationStep);
        }
#endif

        fs::path outputDirectory_;
        DEMExecutionMode mode_;
        bool periodic_;
        bool useLevelSets_;
        std::optional<LevelSetParticleVerletSkins> verletSkins_;
        Real sphereSkin_;
        std::size_t masterSurfaceNode_{static_cast<std::size_t>(-1)};
        std::vector<Vec3> springs_;
    };

    /// Compares a cross-seam history with the same motion translated entirely into the ordinary domain.
    void compareHistories(
        const fs::path& directory,
        DEMExecutionMode mode,
        bool useLevelSets,
        std::optional<LevelSetParticleVerletSkins> verletSkins = std::nullopt,
        Real sphereSkin = 0)
    {
        HistorySolver reference(
            directory / "reference", mode, false, useLevelSets, LevelSetParticleVerletSkins{0, 0});
        HistorySolver periodic(directory / "periodic", mode, true, useLevelSets, verletSkins, sphereSkin);
        // The host callback samples the restored spring and clears the loads on every step.
        for (auto* solver : {&reference, &periodic})
        {
            solver->configure();
            solver->initialize();
            while (solver->stepIndex() < k_steps)
            {
                solver->step();
            }
            solver->finalize();
        }

        const auto& expected = reference.springs();
        const auto& actual = periodic.springs();
        require(expected.size() == k_steps + 1 && actual.size() == expected.size(),
                "The DEMSolver did not report every contact evaluation.");
        require(periodic.finalMasterX() > 8, "The periodic master did not cross the seam.");
        require(norm(actual[k_seamCrossingStep - 1]) > 1e-5 &&
                    norm(actual[k_seamCrossingStep]) > norm(actual[k_seamCrossingStep - 1]) + 1e-5,
                "The loaded tangential spring did not continue across the periodic seam.");
        for (std::size_t step = 0; step < actual.size(); ++step)
        {
            if (norm(actual[step] - expected[step]) > 1e-10)
            {
                throw std::runtime_error(
                    "Periodic tangential history diverged from the translated reference at step " +
                    std::to_string(step) + ".");
            }
        }
    }
    /// Keeps the active periodic interval and accumulated springs through reinitialization.
    void checkBoundaryChanges(
        const fs::path& directory,
        DEMExecutionMode mode,
        bool useLevelSets,
        std::optional<LevelSetParticleVerletSkins> verletSkins = std::nullopt,
        Real sphereSkin = 0)
    {
        HistorySolver solver(directory, mode, true, useLevelSets, verletSkins, sphereSkin);
        solver.configure();
        solver.initialize();
        solver.step();
        solver.finalize();
        const Vec3 loadedSpring = solver.springs().back();
        const auto time = solver.time();
        const auto position = solver.finalMasterX();
        require(norm(loadedSpring) > 1e-5, "The reconfiguration fixture did not accumulate a tangential spring.");

        bool rejected = false;
        try
        {
            solver.setDomain({0, -1, 0}, {8, 9, 8});
        }
        catch (const std::logic_error&)
        {
            rejected = true;
        }
        require(rejected, "The solver accepted new bounds on a nonperiodic axis.");

        solver.setDomain({}, {8, 8, 8});
        solver.addSteps(1);
        solver.initialize();
        solver.finalize();
        require(norm(solver.springs().back() - loadedSpring) <= 1e-12,
                "Reinitialization discarded the tangential spring.");
        require(solver.stepIndex() == 1 && solver.time() == time && solver.finalMasterX() == position,
                "Reinitialization advanced time or moved a particle.");
    }

    /// Uses the same shape at both endpoints to set the period from the actual pair search reach.
    class PeriodicReachSolver final : public DEMSolver
    {
    public:
        using DEMSolver::setLevelSetParticleVerletSkin;
        using DEMSolver::setOutputDirectory;

        void configure() override
        {
            setExecutionCpu(1);
            setPeriodicAxes(true, false, false);
            setGravity({});
            setTimeStep(k_timeStep);

            ParticleMaterial material;
            material.setDensity(1000);
            material.setYoungModulus(20000);
            material.setPoissonRatio(0.25);
            add(material);

            levelset::BoxParticle cube({0.75, 0.75, 0.75});
            cube.setTargetSurfaceSpacing(0.375);
            cube.buildLevelsetGrid(Real{0.125});
            const int geometryIndex = add(cube);
            const auto& geometry = geometries().geometry(geometryIndex);
            const Real reach = geometry.boundingRadius() + geometry.searchBoundingRadius();
            const Real halfPeriod = std::nextafter(reach, std::numeric_limits<Real>::infinity());
            setDomain({}, {2 * halfPeriod, 8, 8});

            LevelSetParticle particle;
            particle.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex, 0);
            particle.setPosition({0.5, 4, 4});
            add(particle);
            particle.setPosition({1.0, 4, 4});
            add(particle);
        }
    };

    /// Leaves only one representable increment above the unbuffered search reach.
    void checkAutomaticPeriodicReach(const fs::path& directory)
    {
        PeriodicReachSolver automatic;
        automatic.setOutputDirectory((directory / "automatic").string());
        automatic.configure();
        automatic.initialize();
        automatic.finalize();

        PeriodicReachSolver manual;
        manual.setOutputDirectory((directory / "manual").string());
        manual.configure();
        manual.setLevelSetParticleVerletSkin(0.125, 0.0625);
        bool rejected = false;
        try
        {
            manual.initialize();
        }
        catch (const std::invalid_argument& error)
        {
            rejected = std::string_view{error.what()}.find("Contact search reach") != std::string_view::npos;
        }
        require(rejected, "An oversized manual Verlet skin passed periodic search reach validation.");
    }

} // namespace

int main(int argc, char* argv[])
{
    try
    {
        require(argc == 2, "Usage: periodicContactHistory cpu|gpu|hybrid");
        const std::string_view modeArgument(argv[1]);
        DEMExecutionMode mode;
        if (modeArgument == "cpu")
        {
            mode = DEMExecutionMode::Cpu;
        }
        else if (modeArgument == "gpu")
        {
            mode = DEMExecutionMode::Gpu;
        }
        else if (modeArgument == "hybrid")
        {
            mode = DEMExecutionMode::Hybrid;
        }
        else
        {
            throw std::invalid_argument("Unknown periodic history execution mode.");
        }
        const TemporaryDirectory directory;
        compareHistories(directory.path_ / "spheres", mode, false);
        compareHistories(directory.path_ / "sphere-verlet", mode, false, std::nullopt, 0.60);
        compareHistories(directory.path_ / "level-set", mode, true);
        // The two skins trigger at different steps as the master crosses the seam.
        compareHistories(
            directory.path_ / "level-set-particle-verlet", mode, true, LevelSetParticleVerletSkins{0.60, 0});
        compareHistories(directory.path_ / "level-set-particle-surface-node-verlet", mode, true,
                         LevelSetParticleVerletSkins{0.60, 0.38});
        checkBoundaryChanges(directory.path_ / "sphere-boundary-changes", mode, false);
        checkBoundaryChanges(directory.path_ / "sphere-verlet-reinitialize", mode, false, std::nullopt, 0.60);
        checkBoundaryChanges(directory.path_ / "level-set-boundary-changes", mode, true);
        checkBoundaryChanges(directory.path_ / "level-set-particle-verlet-reinitialize", mode, true,
                             LevelSetParticleVerletSkins{0.60, 0.38});
        if (mode == DEMExecutionMode::Cpu)
        {
            checkAutomaticPeriodicReach(directory.path_ / "automatic-verlet-periodic-reach");
        }
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "Periodic contact history: %s\n", error.what());
        return 1;
    }
}
