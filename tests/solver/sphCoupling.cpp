/// @file sphCoupling.cpp
#include "../sph/TemporaryWorkingDirectory.h"

#include "geometry/types/myLevelsetGeometry.h"
#include "sph/solver/SPHDEMSolver.h"
#include "sph/wall/SPHWallNormals.h"

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
#include <hdf5.h>
#endif

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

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
            require(stepIndex() == 0 && time() == 0 && totalSteps() == 0,
                    "A restored coupled solver must start with an empty schedule at time zero.");
            initialWallCenter_ = levelSetParticles().host(k_wallRow).position();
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
                wall.position = initialWallCenter_ + time() * k_wallVelocity;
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
        Vec3 initialWallCenter_{k_wallCenter};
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
                "Initialization advanced the fluid or accepted a wall reaction.");
        require(solver.appliedWallState().force == k_externalForce,
                "Initialization did not apply the external load.");
        solver.step();
        require(solver.time() == k_demTimeStep && solver.result().acceptedTime == 0 &&
                solver.result().wallLoads.empty(),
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
    /// Identifies the SPH sidecar referenced from a checked main archive.
    class CheckpointPair
    {
    public:
        std::string id;
        fs::path sidecar;
    };

    /// Reads a fixed-size string attribute from a checkpoint header.
    std::string readArchiveString(hid_t file, const char* name)
    {
        const outputDetail::Attribute attribute{H5Aopen(file, name, H5P_DEFAULT)};
        const outputDetail::DataType type{H5Aget_type(attribute.id())};
        require(H5Tget_class(type.id()) == H5T_STRING && H5Tis_variable_str(type.id()) == 0,
                "A checkpoint header must use fixed-size text.");
        std::string value(H5Tget_size(type.id()), '\0');
        require(H5Aread(attribute.id(), type.id(), value.data()) >= 0, "Could not read a checkpoint string.");
        const auto terminator = value.find('\0');
        if (terminator != std::string::npos)
        {
            value.resize(terminator);
        }
        return value;
    }

    /// Reads a checkpoint metadata integer from its owning file or group.
    std::int64_t readArchiveInteger(hid_t object, const char* name)
    {
        const outputDetail::Attribute attribute{H5Aopen(object, name, H5P_DEFAULT)};
        std::int64_t value{};
        require(H5Aread(attribute.id(), H5T_NATIVE_INT64, &value) >= 0, "Could not read a checkpoint integer.");
        return value;
    }

    /// Checks the v3 DEM main file and its matching SPH sidecar for the requested saved step.
    CheckpointPair readCheckpointPair(const fs::path& main, std::size_t step)
    {
        const outputDetail::File mainFile{H5Fopen(main.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        const outputDetail::Group simulation{H5Gopen2(mainFile.id(), "/simulation", H5P_DEFAULT)};
        const std::string id = readArchiveString(mainFile.id(), "checkpoint_id");
        const std::string kind = readArchiveString(mainFile.id(), "extension_kind");
        const auto name = readArchiveString(mainFile.id(), "extension_file");
        require(readArchiveInteger(mainFile.id(), "format_version") == 3 &&
                    readArchiveInteger(mainFile.id(), "solver_kind") == 1 &&
                    readArchiveInteger(simulation.id(), "step_index") == static_cast<std::int64_t>(step),
                "The main archive must identify a coupled checkpoint at the saved DEM step.");
        require(H5Lexists(mainFile.id(), "/state", H5P_DEFAULT) > 0 &&
                    H5Lexists(mainFile.id(), "/SPH", H5P_DEFAULT) == 0,
                "The main archive must keep DEM state and publish SPH state separately.");
        require(kind == "sph" && id.size() == 32 && id.find_first_not_of("0123456789abcdef") == std::string::npos &&
                    name == "restart.sph." + id + ".fstart",
                "The main archive must reference its generation-specific sibling.");

        const auto sidecar = main.parent_path() / name;
        const outputDetail::File extension{H5Fopen(sidecar.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        require(readArchiveString(extension.id(), "extension_kind") == kind &&
                    readArchiveString(extension.id(), "checkpoint_id") == id &&
                    readArchiveInteger(extension.id(), "dem_step") == static_cast<std::int64_t>(step),
                "The SPH sidecar must match the main archive's kind, generation and DEM step.");
        require(H5Lexists(extension.id(), "/SPH", H5P_DEFAULT) > 0,
                "The SPH sidecar omitted its native solver state.");
        return {id, sidecar};
    }

    /// Creates the historical v2 layout from the current DEM data and unchanged SPH payload.
    void writeLegacyCheckpoint(const fs::path& legacy, const fs::path& main, const fs::path& sidecar)
    {
        fs::copy_file(main, legacy);
        const outputDetail::File file{H5Fopen(legacy.string().c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
        const outputDetail::File extension{H5Fopen(sidecar.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        const outputDetail::Attribute version{H5Aopen(file.id(), "format_version", H5P_DEFAULT)};
        constexpr std::int64_t k_legacyVersion = 2;
        require(H5Ocopy(extension.id(), "/SPH", file.id(), "/SPH", H5P_DEFAULT, H5P_DEFAULT) >= 0 &&
                    H5Awrite(version.id(), H5T_NATIVE_INT64, &k_legacyVersion) >= 0,
                "Could not create a legacy inline v2 checkpoint.");
        for (const char* name : {"checkpoint_id", "extension_kind", "extension_file"})
        {
            require(H5Adelete(file.id(), name) >= 0, "Could not clear sidecar metadata from the legacy fixture.");
        }
    }

    /// Exercises missing and mismatching sidecars before retrying on the same fresh solver.
    void checkInvalidCheckpointPairs(
        const fs::path& directory, const fs::path& main, const CheckpointPair& pair,
        const CheckpointPair& differentPair, std::size_t step)
    {
        fs::create_directories(directory);
        const auto brokenMain = directory / main.filename();
        const auto expectedSidecar = directory / pair.sidecar.filename();
        fs::copy_file(main, brokenMain);
        CouplingProbe retry(directory, false, 1);
        const auto checkRejected = [&](const char* message)
        {
            bool rejected = false;
            try
            {
                retry.loadFastStart(brokenMain);
            }
            catch (const std::exception&)
            {
                rejected = true;
            }
            require(rejected && retry.state() == DEMSolverState::Configurating && retry.stepIndex() == 0 &&
                        retry.time() == 0 && retry.levelSetParticles().size() == 0, message);
        };
        checkRejected("A missing sidecar must fail before publishing DEM state.");
        fs::copy_file(differentPair.sidecar, expectedSidecar);
        checkRejected("A sidecar from a different checkpoint must fail before publishing DEM state.");
        fs::copy_file(pair.sidecar, expectedSidecar, fs::copy_options::overwrite_existing);
        {
            const outputDetail::File file{H5Fopen(expectedSidecar.string().c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
            const outputDetail::Attribute attribute{H5Aopen(file.id(), "dem_step", H5P_DEFAULT)};
            const auto wrongStep = static_cast<std::int64_t>(step + 1);
            require(H5Awrite(attribute.id(), H5T_NATIVE_INT64, &wrongStep) >= 0, "Could not change the sidecar step.");
        }
        checkRejected("A sidecar with an incorrect DEM step must fail before publishing DEM state.");
        fs::copy_file(pair.sidecar, expectedSidecar, fs::copy_options::overwrite_existing);
        retry.loadFastStart(brokenMain);
        require(retry.stepIndex() == 0 && retry.time() == 0 && retry.levelSetParticles().size() == 2,
                "A rejected checkpoint must leave the solver reusable for a valid pair.");
    }

    /// Compares published observations and times in the resumed DEM time coordinates.
    void requireEqualResults(const SPHCouplingResult& actual, const SPHCouplingResult& expected, Real savedDEMTime)
    {
        require(isNearlyEqual(actual.DEMEndpointTime, expected.DEMEndpointTime - savedDEMTime, 1e-12, 0) &&
                    isNearlyEqual(actual.acceptedTime, expected.acceptedTime - savedDEMTime, 1e-12, 0) &&
                    isNearlyEqual(actual.positionCommitTime, expected.positionCommitTime - savedDEMTime, 1e-12, 0),
                "The coupled checkpoint changed the published phase clocks.");
        require(actual.fluid.size() == expected.fluid.size(), "The coupled checkpoint changed fluid count.");
        for (std::size_t row = 0; row < actual.fluid.size(); ++row)
        {
            const auto& a = actual.fluid[row];
            const auto& b = expected.fluid[row];
            require(a.originalId == b.originalId && isNearlyEqual(a.position, b.position) &&
                        isNearlyEqual(a.velocity, b.velocity) && isNearlyEqual(a.density, b.density) &&
                        isNearlyEqual(a.pressure, b.pressure),
                    "The coupled checkpoint changed a published fluid row.");
        }
        require(actual.wallLoads.size() == expected.wallLoads.size(), "The coupled checkpoint changed wall loads.");
        for (std::size_t owner = 0; owner < actual.wallLoads.size(); ++owner)
        {
            const auto& a = actual.wallLoads[owner];
            const auto& b = expected.wallLoads[owner];
            require(isNearlyEqual(a.force, b.force) && isNearlyEqual(a.torque, b.torque) &&
                        isNearlyEqual(a.torqueCenter, b.torqueCenter) &&
                        isNearlyEqual(a.sampleTime, b.sampleTime - savedDEMTime, 1e-12, 0) &&
                        isNearlyEqual(a.wallMotionTime, b.wallMotionTime - savedDEMTime, 1e-12, 0),
                    "The coupled checkpoint changed a cached wall reaction.");
        }
    }

    /// Fails an extension write while retaining the committed coupled archive in place.
    void checkCheckpointPublicationFailure(const fs::path& checkpoint)
    {
        class FailingWriter final : public DEMSolver
        {
        public:
            using DEMSolver::addSteps;
            using DEMSolver::setExecutionCpu;
            using DEMSolver::setOutputDirectory;
            using DEMSolver::stepIndex;

            void configure() override {}

        private:
            std::string_view fastStartExtensionKind() const noexcept override { return "sph"; }

            void writeFastStartExtension(const FastStartFile&) const override
            {
                throw std::runtime_error("Intentional checkpoint extension write failure.");
            }
        };

        FailingWriter writer;
        writer.setExecutionCpu(1);
        writer.setOutputDirectory(checkpoint.parent_path().string());
        writer.loadFastStart(checkpoint);
        writer.addSteps(1);
        bool publicationFailed = false;
        try
        {
            writer.run();
        }
        catch (const std::runtime_error& error)
        {
            publicationFailed = std::string_view(error.what()) == "Intentional checkpoint extension write failure.";
        }
        require(publicationFailed && writer.stepIndex() == 1,
                "An extension publication error must occur after the run's last requested DEM step.");
    }

    /// Compares a fresh loaded solver with uninterrupted execution across a prepared acoustic step.
    void checkFastStart(const fs::path& output, bool prescribedMotion, std::size_t splitStep)
    {
        constexpr std::size_t totalSteps = 240;
        const auto correction = prescribedMotion ? KernelCorrection::Linear : KernelCorrection::None;
        CouplingProbe continuous(output / "continuous", prescribedMotion, 1, correction);
        continuous.configure();
        continuous.addSteps(splitStep);
        continuous.run();
        continuous.addSteps(totalSteps - splitStep);
        continuous.run();
        require(fs::is_regular_file(output / "continuous/animation/fluid/frame_step_000000000000.vtkhdf"),
                "The first coupled step did not record the initial fluid frame.");

        CouplingProbe first(output / "first", prescribedMotion, 1, correction);
        first.configure();
        first.addSteps(splitStep);
        first.run();
        const auto checkpoint = output / "first" / "restart.fstart";
        require(fs::is_regular_file(checkpoint), "The successful coupled run did not publish restart.fstart.");
        require(!fs::exists(checkpoint.parent_path() / "SPHDEM.fstart"),
                "A new coupled run wrote the legacy checkpoint name.");
        require(first.result().acceptedTime < first.time(),
                "The split endpoint did not exercise a carried acoustic phase.");
        const auto pair = readCheckpointPair(checkpoint, splitStep);

        class DEMLoadProbe final : public DEMSolver
        {
        public:
            void configure() override {}
        };
        DEMLoadProbe demOnly;
        bool rejectedOtherKind = false;
        try
        {
            demOnly.loadFastStart(checkpoint);
        }
        catch (const std::invalid_argument& error)
        {
            rejectedOtherKind = std::string(error.what()) == "The fast-start file belongs to a different solver type.";
        }
        require(rejectedOtherKind, "Pure DEM must reject the coupled restart.fstart based on its solver kind.");

        const auto restoredDirectory = output / "restored";
        fs::create_directories(restoredDirectory);
        const auto legacyArchive = restoredDirectory / "SPHDEM.fstart";
        writeLegacyCheckpoint(legacyArchive, checkpoint, pair.sidecar);
        {
            CouplingProbe restored(restoredDirectory, prescribedMotion, 1);
            restored.configureResume(legacyArchive, totalSteps - splitStep);
            require(restored.stepIndex() == 0 && restored.time() == 0,
                    "The fresh solver did not start its own DEM clock.");
            restored.initialize();
            require(fs::is_regular_file(legacyArchive), "Output cleanup removed the selected input archive.");
            require(restored.externalEvaluationCount() == 1, "Checkpoint initialization did not evaluate DEM loads once.");
            requireEqualResults(restored.result(), first.result(), first.time());
            restored.finalize();
        }

        if (!prescribedMotion)
        {
            const auto differentPair = readCheckpointPair(output / "continuous" / "restart.fstart", totalSteps);
            checkInvalidCheckpointPairs(output / "invalid-pair", checkpoint, pair, differentPair, splitStep);
            checkCheckpointPublicationFailure(checkpoint);
            require(readCheckpointPair(checkpoint, splitStep).id == pair.id,
                    "A failed publication replaced the previous committed checkpoint pair.");
        }

        CouplingProbe resumed(checkpoint.parent_path(), prescribedMotion, 1);
        resumed.configureResume(checkpoint, totalSteps - splitStep);
        resumed.run();
        require(resumed.externalEvaluationCount() == totalSteps - splitStep + 1,
                "The resumed run did not evaluate one load at initialization and one per completed step.");
        const auto actualWall = resumed.appliedWallState();
        const auto expectedWall = continuous.appliedWallState();
        require(resumed.stepIndex() == totalSteps - splitStep &&
                    isNearlyEqual(resumed.time(), continuous.time() - first.time(), 1e-12, 0) &&
                    isNearlyEqual(actualWall.position, expectedWall.position) &&
                    isNearlyEqual(actualWall.force, expectedWall.force) &&
                    isNearlyEqual(actualWall.torque, expectedWall.torque),
                "The restored DEM trajectory or wall reaction differs from the reinitialized live solver.");
        requireEqualResults(resumed.result(), continuous.result(), first.time());
        require(fs::is_regular_file(output / "first/animation/frame_step_000000000000.vtkhdf") &&
                    fs::is_regular_file(output / "first/animation/fluid/frame_step_000000000000.vtkhdf"),
                "The coupled continuation did not write the DEM and fluid initial frames.");
        const auto resumedPair = readCheckpointPair(checkpoint, totalSteps - splitStep);
        require(resumedPair.id != pair.id && !fs::exists(pair.sidecar),
                "A successful same-directory continuation must replace the previous checkpoint generation.");

        CouplingProbe reloaded(output / "reloaded", prescribedMotion, 1);
        reloaded.configureResume(checkpoint, 1);
        reloaded.run();
        require(reloaded.stepIndex() == 1 && reloaded.time() == k_demTimeStep &&
                    fs::is_regular_file(output / "reloaded/animation/fluid/frame_step_000000000000.vtkhdf"),
                "A second continuation did not start at a new time origin.");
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
