/// @file sphCoupling.cpp
#include "../sph/TemporaryWorkingDirectory.h"

#include "geometry/types/myLevelsetGeometry.h"
#include "sph/solver/SPHDEMSolver.h"
#include "sph/wall/SPHWallNormals.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
    namespace fs = std::filesystem;
    using namespace fundem;

    constexpr Real k_spacing = 0.05;
    constexpr Real k_referenceDensity = 1000;
    constexpr Real k_mass = k_referenceDensity * k_spacing * k_spacing * k_spacing;
    constexpr Real k_demTimeStep = 0.0001;
    const Vec3 k_wallCenter{0, -0.05, 0};
    const Vec3 k_wallVelocity{0.25, 0, 0};
    const Vec3 k_externalForce{1, 2, 3};
    const Vec3 k_externalTorque{0.25, 0.5, -0.75};
    constexpr auto k_wallRow = std::size_t{1};

    struct AppliedWallState
    {
        Vec3 position;
        Vec3 force;
        Vec3 torque;
    };

    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    void checkBoxWallNormals()
    {
        Vec3 normal;
        const WallMotion motion{{10, 20, 30}};
        const SPHWallNormalShape box{{{}, {1, 1, 1}}};
        require(computeSPHBoxNormal(normal, box, motion, {10.75, 20.75, 30}) && normal == Vec3{1, 0, 0},
                "An exact box face tie must choose the first axis.");

        const SPHWallNormalShape floor{{{}, {1.5, 1.5, 0.5}}};
        const SPHWallNormalShape sideX{{{}, {0.25, 1.5, 1}}};
        const SPHWallNormalShape sideY{{{}, {1, 0.25, 1}}};
        std::vector<std::optional<SPHWallNormalShape>> walls{sideX, sideX, sideY, sideY, floor};
        const std::vector<WallMotion> poses{{{-1.25, 0, 1}}, {{1.25, 0, 1}}, {{0, -1.25, 1}},
                                           {{0, 1.25, 1}}, {{0, 0, -0.5}}};
        connectSPHWallBoxes(walls, poses, std::vector<bool>(walls.size()));
        require(walls.front()->opening.has_value(), "Joined tank slabs must share the cavity for wall normals.");
        const Vec3 cavityCornerNormal{std::sqrt(0.5), std::sqrt(0.5), 0};
        require(computeSPHBoxNormal(normal, *walls.front(), poses.front(), {-1.125, -1.125, 0.25}) &&
                    norm(normal - cavityCornerNormal) < 1e-14,
                "A tank corner must point toward the nearest cavity edge.");
    }

    class CouplingProbe final : public SPHDEMSolver
    {
    public:
        CouplingProbe(const fs::path& output, bool prescribedMotion, int cpuThreadCount = 4,
                      KernelCorrection correction = KernelCorrection::None)
            : output_(output), prescribedMotion_(prescribedMotion), cpuThreadCount_(cpuThreadCount),
              correction_(correction)
        {
        }
        using DEMSolver::addSteps;
        using DEMSolver::levelSetParticles;
        using DEMSolver::stepIndex;
        using DEMSolver::time;
        using SPHDEMSolver::step;

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        /// Supplies only execution and output controls for a model restored from a checkpoint.
        void configureResume(const fs::path& checkpoint, std::size_t additionalSteps)
        {
            setExecutionCpu(cpuThreadCount_);
            setOutputDirectory(output_.string());
            loadFastStart(checkpoint);
            addSteps(additionalSteps);
        }

        std::size_t externalEvaluationCount() const noexcept
        {
            return externalEvaluationCount_;
        }
#endif

        void configure() override
        {
            setExecutionCpu(cpuThreadCount_);
            setDomain({-1, -1, -1}, {1, 1, 1});
            setTimeStep(k_demTimeStep);
            setGravity({0, -9.81, 0});
            setOutputDirectory(output_.string());
            setWallLoadOutputEnabled(true);
            setFluidConfig({{-1, -1, -1}, {1, 1, 1},
                            {k_spacing, 1.3 * k_spacing, k_referenceDensity, 20, 0.001}, 1, correction_});
            setWallSampling({0, 0, 0}, k_spacing);

            ParticleMaterial material;
            material.setDensity(1000);
            material.setYoungModulus(20000);
            material.setPoissonRatio(0.25);
            const int materialIndex = add(material);

            levelset::BoxWall box({0.4, 0.1, 0.4});
            box.buildLevelsetGrid(0.025, 4);
            LevelSetParticle wall;
            wall.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), add(box), materialIndex);
            wall.setInfiniteMass();
            wall.setPosition({-0.6, 0.6, 0.6});
            add(wall);
            wall.setPosition(k_wallCenter);
            require(bindLevelSetWall(static_cast<std::size_t>(add(wall)), prescribedMotion_) == 0,
                    "The first wall binding must be indexed by owner zero.");

            for (int z = -2; z < 2; ++z)
            {
                for (int y = 0; y < 3; ++y)
                {
                    for (int x = -2; x < 2; ++x)
                    {
                        add(FluidParticleInput{k_spacing * Vec3{x + 0.5, y + 0.5, z + 0.5},
                                               {0, -0.1, 0}, k_mass, k_referenceDensity, std::nullopt});
                    }
                }
            }
        }

        AppliedWallState appliedWallState() const
        {
            const auto& wall = levelSetParticles().host(k_wallRow);
            return {wall.position(), wall.force(), wall.torque()};
        }

    private:
        void applyPrescribedMotionCpu(const DEMParticleMotionHost<Sphere>&,
                                      const DEMParticleMotionHost<LevelSetParticle>& walls,
                                      std::size_t) override
        {
            if (prescribedMotion_)
            {
                const auto wall = walls[k_wallRow];
                wall.position = k_wallCenter + time() * k_wallVelocity;
                wall.velocity = k_wallVelocity;
            }
        }

        void applyExternalLoadsCpu(
            const DEMParticleStatesHost<Sphere>&, const DEMParticleStatesHost<LevelSetParticle>& walls,
            const SphereRelatedInteractionStorage&, const SphereRelatedInteractionStorage&,
            const LevelSetInteractionStorage&, std::size_t) override
        {
#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
            ++externalEvaluationCount_;
#endif
            walls[k_wallRow].force += k_externalForce;
            walls[k_wallRow].torque += k_externalTorque;
        }

        fs::path output_;
        bool prescribedMotion_;
        int cpuThreadCount_;
        KernelCorrection correction_;
#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        std::size_t externalEvaluationCount_{};
#endif
    };

    void checkCoupling(const fs::path& output, bool prescribedMotion)
    {
        CouplingProbe solver(output, prescribedMotion);
        solver.configure();
        solver.addSteps(100);
        solver.initialize();
        require(solver.result().acceptedTime == 0 && solver.result().wallLoads.empty(),
                "A newly initialized wall must wait for the first native acoustic reaction.");
        require(solver.appliedWallState().force == k_externalForce,
                "The initialization hook did not preserve the existing external load.");
        solver.step();
        require(solver.time() == k_demTimeStep && solver.result().acceptedTime == 0,
                "The first DEM step accepted an acoustic step longer than its time window.");

        for (int step = 1; step < 100 && solver.result().wallLoads.empty(); ++step)
        {
            solver.step();
        }
        const auto& result = solver.result();
        require(result.acceptedTime > 0 && result.acceptedTime <= solver.time() && result.wallLoads.size() == 1,
                "The wall did not receive a completed native acoustic reaction.");
        const auto load = result.wallLoads.front();
        require(load.force.y < 0 && load.sampleTime == result.acceptedTime && load.wallMotionTime < load.sampleTime,
                "The test wall has the wrong reaction direction or sample times.");
        const auto checkAppliedLoad = [&](const WallLoad& sample)
        {
            const auto wall = solver.appliedWallState();
            const Vec3 sampleCenter = prescribedMotion ? k_wallCenter + sample.wallMotionTime * k_wallVelocity
                                                       : k_wallCenter;
            require(normSquared(sample.torqueCenter - sampleCenter) < 1e-24,
                    "The native wall load uses the wrong sampled torque center.");
            const Vec3 torqueShift = cross(sample.torqueCenter - wall.position, sample.force);
            if (prescribedMotion)
            {
                require(torqueShift.z != 0, "The moving wall fixture did not exercise the torque shift.");
            }
            require(norm(wall.force - (k_externalForce + sample.force)) < 1.e-12 &&
                        norm(wall.torque - (k_externalTorque + (sample.torque + torqueShift))) < 1.e-12,
                    "The coupling callback did not add the shifted reaction after the existing external loads.");
        };
        checkAppliedLoad(load);

        solver.step();
        require(solver.result().wallLoads.front().sampleTime == load.sampleTime,
                "The accepted wall reaction was not held while waiting for the next complete acoustic step.");
        checkAppliedLoad(load);

        solver.finalize();
        solver.run();
        require(solver.result().acceptedTime > load.sampleTime && solver.result().acceptedTime <= solver.time(),
                "Resuming the same solver did not continue its native time state.");
        checkAppliedLoad(solver.result().wallLoads.front());

        std::ifstream wallLoadsCsv(output / "diagnostics" / "wall_loads.csv");
        std::string header;
        require(std::getline(wallLoadsCsv, header) &&
                    header == "step,dem_time,level_set_row,load_sample_time,wall_motion_time,"
                              "torque_center_x,torque_center_y,torque_center_z,"
                              "force_x,force_y,force_z,torque_x,torque_y,torque_z",
                "The wall-load CSV must label the torque center and preserve column order.");
        std::string firstLoad;
        require(std::getline(wallLoadsCsv, firstLoad) && !firstLoad.empty(),
                "The wall-load CSV did not contain a reaction record.");
    }

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
    /// Checks exact published observations in original fluid and wall owner order.
    void requireEqualResults(const SPHCouplingResult& actual, const SPHCouplingResult& expected)
    {
        require(actual.DEMEndpointTime == expected.DEMEndpointTime && actual.acceptedTime == expected.acceptedTime &&
                    actual.positionCommitTime == expected.positionCommitTime,
                "The coupled checkpoint changed the published phase clocks.");
        require(actual.fluid.size() == expected.fluid.size(), "The coupled checkpoint changed fluid count.");
        for (std::size_t row = 0; row < actual.fluid.size(); ++row)
        {
            const auto& a = actual.fluid[row];
            const auto& b = expected.fluid[row];
            require(a.originalId == b.originalId && a.position == b.position && a.velocity == b.velocity &&
                        a.density == b.density && a.pressure == b.pressure,
                    "The coupled checkpoint changed a published fluid row.");
        }
        require(actual.wallLoads.size() == expected.wallLoads.size(), "The coupled checkpoint changed wall loads.");
        for (std::size_t owner = 0; owner < actual.wallLoads.size(); ++owner)
        {
            const auto& a = actual.wallLoads[owner];
            const auto& b = expected.wallLoads[owner];
            require(a.force == b.force && a.torque == b.torque && a.torqueCenter == b.torqueCenter &&
                        a.sampleTime == b.sampleTime && a.wallMotionTime == b.wallMotionTime,
                    "The coupled checkpoint changed a cached wall reaction.");
        }
    }

    /// Compares a fresh loaded solver with uninterrupted execution across a prepared acoustic step.
    void checkFastStart(const fs::path& output, bool prescribedMotion, std::size_t splitStep)
    {
        constexpr std::size_t totalSteps = 240;
        const auto correction = prescribedMotion ? KernelCorrection::Linear : KernelCorrection::None;
        CouplingProbe continuous(output / "continuous", prescribedMotion, 1, correction);
        continuous.configure();
        continuous.addSteps(totalSteps);
        continuous.run();

        CouplingProbe first(output / "first", prescribedMotion, 1, correction);
        first.configure();
        first.addSteps(splitStep);
        first.run();
        const auto checkpoint = output / "first" / "SPHDEM.fstart";
        require(fs::is_regular_file(checkpoint), "The successful coupled run did not publish a checkpoint.");
        require(first.result().acceptedTime < first.time(),
                "The split endpoint did not exercise a carried acoustic phase.");

        {
            CouplingProbe restored(output / "restored", prescribedMotion, 1);
            restored.configureResume(checkpoint, totalSteps - splitStep);
            require(restored.stepIndex() == splitStep && restored.time() == first.time(),
                    "The fresh solver did not load the saved DEM clock.");
            restored.initialize();
            require(restored.externalEvaluationCount() == 0, "Checkpoint initialization reevaluated the saved DEM loads.");
            requireEqualResults(restored.result(), first.result());
            restored.finalize();
        }

        CouplingProbe resumed(output / "resumed", prescribedMotion, 1);
        resumed.configureResume(checkpoint, totalSteps - splitStep);
        resumed.run();
        require(resumed.externalEvaluationCount() == totalSteps - splitStep,
                "The resumed run repeated or skipped a native load callback.");
        const auto actualWall = resumed.appliedWallState();
        const auto expectedWall = continuous.appliedWallState();
        require(resumed.stepIndex() == totalSteps && resumed.time() == continuous.time() &&
                    actualWall.position == expectedWall.position && actualWall.force == expectedWall.force &&
                    actualWall.torque == expectedWall.torque,
                "The restored DEM trajectory or wall reaction differs from the uninterrupted run.");
        requireEqualResults(resumed.result(), continuous.result());
        require(fs::is_regular_file(output / "resumed" / "SPHDEM.fstart"),
                "A successful continuation did not publish its new coupled checkpoint.");
    }
#endif
} // namespace

int main()
{
    try
    {
        const fundem::test::TemporaryWorkingDirectory workingDirectory;
        checkBoxWallNormals();
        checkCoupling("DEM-fixed", false);
        checkCoupling("DEM-moving", true);
#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        checkFastStart("checkpoint-fixed", false, 1);
        checkFastStart("checkpoint-moving", true, 23);
#endif
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
