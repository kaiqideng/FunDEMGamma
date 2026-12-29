/// @file sphCoupling.cpp
#include "../sph/TemporaryWorkingDirectory.h"

#include "geometry/types/myLevelsetGeometry.h"
#include "math/Constants.h"
#include "sph/solver/SPHDEMSolver.h"
#include "sph/wall/SPHWallNormals.h"

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
#include "OutputChecks.h"
#include "data/FastStart.h"
#include <hdf5.h>
#endif

#include <algorithm>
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
    constexpr Real k_smoothingLength = 1.3 * k_spacing;
    constexpr Real k_soundSpeed = 20;
    constexpr Real k_initialFluidSpeed = 0.1;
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
        Vec3 position_;
        Vec3 force_;
        Vec3 torque_;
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
        require(walls.front()->opening_.has_value(), "Joined tank slabs must share the cavity for wall normals.");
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
        using DEMSolver::setAnimationOutputIntervalSteps;
        using DEMSolver::stepIndex;
        using DEMSolver::setTimeStep;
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
            configurePlate({}, true);
        }

        /// Selects the plate's initial translation and whether fluid reactions can accelerate it.
        void configurePlate(const Vec3& initialVelocity, bool infiniteMass, Real fluidOffsetX = 0,
                            Real surfaceTension = 0)
        {
            setExecutionCpu(cpuThreadCount_);
            setDomain({-1, -1, -1}, {1, 1, 1});
            setTimeStep(k_demTimeStep);
            setGravity({0, -9.81, 0});
            setOutputDirectory(output_.string());
            setWallLoadOutputEnabled(true);
            setFluidConfig({{-1, -1, -1}, {1, 1, 1},
                            {k_spacing, k_smoothingLength, k_referenceDensity, k_soundSpeed, 0.001, surfaceTension},
                            1, correction_});
            setWallSampling({0, 0, 0}, k_spacing);

            ParticleMaterial material;
            material.setDensity(1000);
            material.setYoungModulus(20000);
            material.setPoissonRatio(0.25);
            const int materialIndex = add(material);

            levelset::BoxWall box({0.4, 0.1, 0.4});
            box.buildLevelsetGrid(0.025, 4, infiniteMass);
            LevelSetParticle wall;
            wall.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), add(box), materialIndex);
            auto unboundWall = wall;
            unboundWall.setInfiniteMass();
            unboundWall.setPosition({-0.6, 0.6, 0.6});
            add(unboundWall);
            wall.setPosition(k_wallCenter);
            wall.setVelocity(initialVelocity);
            require(bindLevelSetWall(static_cast<std::size_t>(add(wall)), prescribedMotion_) == 0,
                    "The first wall binding must be indexed by owner zero.");

            for (int z = -2; z < 2; ++z)
            {
                for (int y = 0; y < 3; ++y)
                {
                    for (int x = -2; x < 2; ++x)
                    {
                        const Vec3 position = k_spacing * Vec3{x + 0.5, y + 0.5, z + 0.5} + Vec3{fluidOffsetX, 0, 0};
                        add(FluidParticleInput{position, {0, -k_initialFluidSpeed, 0}, k_mass, k_referenceDensity,
                                               std::nullopt});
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
                wall.position_ = initialWallCenter_ + time() * k_wallVelocity;
                wall.velocity_ = k_wallVelocity;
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
            walls[k_wallRow].force_ += k_externalForce;
            walls[k_wallRow].torque_ += k_externalTorque;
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
        require(solver.result().acceptedTime_ == 0 && solver.result().wallLoads_.empty(),
                "Initialization advanced the fluid or accepted a wall reaction.");
        require(solver.appliedWallState().force_ == k_externalForce,
                "Initialization did not apply the external load.");
        solver.step();
        require(solver.time() == k_demTimeStep && solver.result().acceptedTime_ == 0 &&
                solver.result().wallLoads_.empty(),
                "The first DEM step accepted an acoustic step longer than its time window.");

        for (int step = 1; step < 100 && solver.result().wallLoads_.empty(); ++step)
        {
            solver.step();
        }
        const auto& result = solver.result();
        require(result.acceptedTime_ > 0 && result.acceptedTime_ <= solver.time() && result.wallLoads_.size() == 1,
                "The wall did not receive a completed native acoustic reaction.");
        const auto load = result.wallLoads_.front();
        require(load.force_.y < 0 && load.sampleTime_ == result.acceptedTime_ &&
                    load.wallMotionTime_ < load.sampleTime_,
                "The test wall has the wrong reaction direction or sample times.");
        const auto checkAppliedLoad = [&](const WallLoad& sample)
        {
            const auto wall = solver.appliedWallState();
            const Vec3 sampleCenter = prescribedMotion ? k_wallCenter + sample.wallMotionTime_ * k_wallVelocity
                                                       : k_wallCenter;
            require(normSquared(sample.torqueCenter_ - sampleCenter) < 1e-24,
                    "The native wall load uses the wrong sampled torque center.");
            const Vec3 torqueShift = cross(sample.torqueCenter_ - wall.position_, sample.force_);
            if (prescribedMotion)
            {
                require(torqueShift.z != 0, "The moving wall fixture did not exercise the torque shift.");
            }
            require(norm(wall.force_ - (k_externalForce + sample.force_)) < 1.e-12 &&
                        norm(wall.torque_ - (k_externalTorque + (sample.torque_ + torqueShift))) < 1.e-12,
                    "The coupling callback did not add the shifted reaction after the existing external loads.");
        };
        checkAppliedLoad(load);

        solver.step();
        require(solver.result().wallLoads_.front().sampleTime_ == load.sampleTime_,
                "The accepted wall reaction was not held while waiting for the next complete acoustic step.");
        checkAppliedLoad(load);

        solver.finalize();
        solver.run();
        require(solver.result().acceptedTime_ > load.sampleTime_ && solver.result().acceptedTime_ <= solver.time(),
                "Resuming the same solver did not continue its native time state.");
        checkAppliedLoad(solver.result().wallLoads_.front());

        std::ifstream wallLoadsCsv(output / "time_series/wall_loads.csv");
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

    constexpr Real k_columnSpacing = 0.008;

    /// A small wall-free fluid column isolates the acoustic and advection clocks from DEM contacts.
    class FluidColumn final : public SPHDEMSolver
    {
    public:
        explicit FluidColumn(const fs::path& output, Real referenceVelocity = 1)
            : referenceVelocity_(referenceVelocity)
        {
            setExecutionCpu(1);
            setOutputDirectory(output.string());
        }

        using DEMSolver::addSteps;
        using DEMSolver::time;
        using SPHDEMSolver::add;
        using SPHDEMSolver::setGravity;

        /// Sets the shared fluid parameters for a column or an initially empty jet domain.
        void configureDomain(Real surfaceTension = 0)
        {
            setDomain({-0.08, -0.08, -0.08}, {0.08, 0.08, 0.08});
            setTimeStep(k_demTimeStep);
            setGravity({});
            setFluidConfig({{-0.08, -0.08, -0.08}, {0.08, 0.08, 0.08},
                            {k_columnSpacing, 0.01, k_referenceDensity, 20, 0.001, surfaceTension}, referenceVelocity_});
        }

        void configure() override
        {
            configureDomain();
            constexpr Real k_columnMass = k_referenceDensity * k_columnSpacing * k_columnSpacing * k_columnSpacing;
            for (int z = -2; z < 2; ++z)
            {
                for (int y = 0; y < 3; ++y)
                {
                    for (int x = -2; x < 2; ++x)
                    {
                        add(FluidParticleInput{k_columnSpacing * Vec3{x + 0.5, y + 0.5, z + 0.5},
                                               {}, k_columnMass, k_referenceDensity, std::nullopt});
                    }
                }
            }
        }

    private:
        Real referenceVelocity_;
    };

    /// The last fraction of a capillary window must reach the next DEM exchange.
    void checkCapillaryExchange(const fs::path& output)
    {
        FluidColumn solver(output);
        constexpr Real k_limit = 2.5 * k_demTimeStep;
        constexpr Real k_h = 0.01;
        solver.configureDomain(0.36 * k_referenceDensity * k_h * k_h * k_h / (k_twoPi * k_limit * k_limit));
        solver.add(FluidParticleInput{{}, {}, k_referenceDensity * k_columnSpacing * k_columnSpacing * k_columnSpacing,
                                      k_referenceDensity, {}});
        solver.addSteps(3);
        solver.run();
        require(std::abs(solver.result().positionCommitTime_ - k_limit) < 1.e-12 &&
                    std::abs(solver.result().acceptedTime_ - 3 * k_demTimeStep) < 1.e-12,
                "The coupling clock skipped the remainder of the capillary window.");
    }

    /// A zero initial speed must not prevent gravity-driven motion from reaching committed positions.
    void checkGravityStartup(const fs::path& output)
    {
        FluidColumn solver(output, 0);
        solver.configure();
        solver.setGravity({0, -9.81, 0});
        constexpr Real k_initialHeight = 0.5 * k_columnSpacing;
        solver.addSteps(400);
        solver.run();
        const auto& result = solver.result();
        require(!result.fluid_.empty() && result.positionCommitTime_ > 0 &&
                    result.positionCommitTime_ <= result.acceptedTime_ &&
                    result.fluid_.front().position_.y < k_initialHeight && result.fluid_.front().velocity_.y < 0,
                "A fluid at rest with zero reference velocity did not commit its fall under gravity.");
    }

    /// At rest the acoustic limit 0.6 h / c is exactly three DEM steps for this column.
    void checkAcousticEndpoint(const fs::path& output)
    {
        FluidColumn continuous(output / "continuous");
        continuous.configure();
        continuous.addSteps(3);
        continuous.run();
        require(isNearlyEqual(continuous.result().acceptedTime_, continuous.time()),
                "The acoustic endpoint did not coincide with the third DEM step.");

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        FluidColumn first(output / "first");
        first.configure();
        first.addSteps(1);
        first.run();
        require(first.result().acceptedTime_ == 0, "A partial acoustic step was accepted prematurely.");

        FluidColumn resumed(output / "resumed");
        resumed.loadFastStart(output / "first" / "checkpoint/restart.fstart");
        resumed.addSteps(2);
        resumed.run();
        require(isNearlyEqual(resumed.result().acceptedTime_, resumed.time()) &&
                    isNearlyEqual(resumed.result().acceptedTime_ + first.time(), continuous.result().acceptedTime_),
                "Resetting the DEM clock deferred an acoustic step that ends exactly at the restored endpoint.");
#endif
    }

    /// Compares published observations and times in the resumed DEM time coordinates.
    void requireEqualResults(const SPHCouplingResult& actual, const SPHCouplingResult& expected, Real savedDEMTime)
    {
        require(isNearlyEqual(actual.DEMEndpointTime_, expected.DEMEndpointTime_ - savedDEMTime, 1e-12, 0) &&
                    isNearlyEqual(actual.acceptedTime_, expected.acceptedTime_ - savedDEMTime, 1e-12, 0) &&
                    isNearlyEqual(actual.positionCommitTime_, expected.positionCommitTime_ - savedDEMTime, 1e-12, 0),
                "The coupled checkpoint changed the published phase clocks.");
        require(actual.jetCount_ == expected.jetCount_ && actual.fluid_.size() == expected.fluid_.size(),
                "The coupled checkpoint changed the number of jets or fluid particles.");
        for (std::size_t row = 0; row < actual.fluid_.size(); ++row)
        {
            const auto& a = actual.fluid_[row];
            const auto& b = expected.fluid_[row];
            require(a.originalId_ == b.originalId_ && a.jetIndex_ == b.jetIndex_ && a.isJetInlet_ == b.isJetInlet_ &&
                        isNearlyEqual(a.position_, b.position_) &&
                        isNearlyEqual(a.velocity_, b.velocity_) && isNearlyEqual(a.density_, b.density_) &&
                        isNearlyEqual(a.pressure_, b.pressure_),
                    "The coupled checkpoint changed a published fluid row.");
        }
        require(actual.wallLoads_.size() == expected.wallLoads_.size(), "The coupled checkpoint changed wall loads.");
        for (std::size_t owner = 0; owner < actual.wallLoads_.size(); ++owner)
        {
            const auto& a = actual.wallLoads_[owner];
            const auto& b = expected.wallLoads_[owner];
            require(isNearlyEqual(a.force_, b.force_) && isNearlyEqual(a.torque_, b.torque_) &&
                        isNearlyEqual(a.torqueCenter_, b.torqueCenter_) &&
                        isNearlyEqual(a.sampleTime_, b.sampleTime_ - savedDEMTime, 1e-12, 0) &&
                        isNearlyEqual(a.wallMotionTime_, b.wallMotionTime_ - savedDEMTime, 1e-12, 0),
                    "The coupled checkpoint changed a cached wall reaction.");
        }
    }

    /// Five points per layer, six layers in total, with the outlet below the initial fluid column.
    constexpr FluidJet k_delayedJet{{-0.016, -0.045, 0}, {3, 0, 0}, k_columnSpacing, 2, 0.004, 0.024};

    /// Invalid inlets must be rejected before any fluid step is taken.
    void checkInvalidJets(const fs::path& output)
    {
        auto zeroSpeed = k_delayedJet;
        zeroSpeed.speed_ = 0;
        auto zeroDirection = k_delayedJet;
        zeroDirection.direction_ = {};
        for (const auto& jet : {zeroSpeed, zeroDirection})
        {
            FluidColumn solver(output);
            solver.configure();
            bool rejected = false;
            try
            {
                solver.add(jet);
                solver.initialize();
            }
            catch (const std::invalid_argument&)
            {
                rejected = true;
            }
            require(rejected, "A jet with zero speed or direction was accepted.");
        }
    }

    /// Two signed directions share one fluid body, but only their own unreleased layers are constrained.
    void checkJetVelocityConditions(const fs::path& output, Real surfaceTension = 0)
    {
        FluidColumn solver(output, 2);
        solver.configureDomain(surfaceTension);
        solver.setGravity({0, 0, -9.81});
        solver.add(FluidJet{{0, 0.04, 0}, {-4, 3, 0}, k_columnSpacing, 2, 0, 0.024});
        solver.add(FluidJet{{0, -0.04, 0}, {0, 0, -1}, k_columnSpacing, 1, 0, 0.032});
        solver.addSteps(60);
        solver.run();

        // At 6 ms the oblique jet releases its second disk. The vertical jet released one at 4 ms.
        std::size_t released[2]{};
        std::size_t constrained[2]{};
        for (const auto& row : solver.result().fluid_)
        {
            require(row.jetIndex_ == 0 || row.jetIndex_ == 1, "Unexpected jet index.");
            if (row.isJetInlet_)
            {
                const Vec3 expectedVelocity = row.jetIndex_ == 0 ? Vec3{-1.6, 1.2, 0} : Vec3{0, 0, -1};
                require(isNearlyEqual(row.velocity_, expectedVelocity), "Wrong native inlet velocity.");
                ++constrained[row.jetIndex_];
            }
            else
            {
                ++released[row.jetIndex_];
            }
        }
        require(released[0] == 10 && released[1] == 5 && constrained[0] == 20 && constrained[1] == 15,
                "A velocity boundary changed its jet's release schedule.");
    }

    /// Check the two source populations after injection and the first native reorder.
    void checkColumnWithJet(const fs::path& output)
    {
        FluidColumn solver(output, 20);
        solver.configure();
        require(solver.add(k_delayedJet) == 0, "Initial fluid particles must not consume jet indices.");
        solver.addSteps(300);
        solver.run();
        const auto& result = solver.result();
        constexpr std::size_t k_columnCount = 4 * 3 * 4;
        require(result.jetCount_ == 1 && result.fluid_.size() == k_columnCount + 6 * 5,
                "The combined column and jet have the wrong particle count.");
        for (std::size_t id = 0; id < result.fluid_.size(); ++id)
        {
            const auto& row = result.fluid_[id];
            const bool fromJet = id >= k_columnCount;
            require(row.originalId_ == id && row.jetIndex_ == (fromJet ? 0 : -1) && !row.isJetInlet_ &&
                        (row.position_.y < -0.025) == fromJet,
                    "Appending and sorting jet particles changed their source or original ID.");
        }
    }

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
    /// A checkpoint before the first jet starts has no particle rows but retains the inlet clock.
    void checkEmptyJetCheckpoint(const fs::path& output, Real surfaceTension = 0)
    {
        FluidColumn first(output / "first");
        first.configureDomain(surfaceTension);
        first.add(k_delayedJet);
        first.addSteps(17);
        first.run();
        require(first.result().fluid_.empty() && first.result().jetCount_ == 1,
                "An inactive jet must not seed an empty tank before its start time.");

        FluidColumn resumed(output / "resumed");
        resumed.loadFastStart(output / "first" / "checkpoint/restart.fstart");
        resumed.addSteps(43);
        resumed.run();

        FluidColumn continuous(output / "continuous");
        continuous.configureDomain(surfaceTension);
        continuous.add(k_delayedJet);
        continuous.addSteps(60);
        continuous.run();
        requireEqualResults(resumed.result(), continuous.result(), first.time());

        // At 6 ms the first layer crosses the outlet and one replacement joins the four-layer buffer.
        const auto& rows = resumed.result().fluid_;
        require(rows.size() == 25, "Resuming from zero particles shifted the first layer crossing.");
        for (std::size_t id = 0; id < rows.size(); ++id)
        {
            const auto& row = rows[id];
            require(row.originalId_ == id && row.jetIndex_ == 0 && row.isJetInlet_ == (id >= 5) &&
                        isNearlyEqual(row.velocity_, Vec3{2, 0, 0}),
                    "The restored jet lost its layer order, normalized velocity or release state.");
        }
    }
#endif

    /// A translating infinite-mass plate must move its SPH boundary even without a motion callback.
    void checkInitialWallVelocity(const fs::path& output)
    {
        CouplingProbe solver(output, false, 1);
        solver.configurePlate(k_wallVelocity, true);
        solver.addSteps(100);
        solver.run();
        const auto& loads = solver.result().wallLoads_;
        require(loads.size() == 1 && loads.front().wallMotionTime_ > 0,
                "The moving plate did not produce a sampled wall reaction.");
        const auto& load = loads.front();
        require(isNearlyEqual(solver.appliedWallState().position_, k_wallCenter + solver.time() * k_wallVelocity) &&
                    isNearlyEqual(load.torqueCenter_, k_wallCenter + load.wallMotionTime_ * k_wallVelocity),
                "An infinite-mass plate moved in DEM but its SPH torque center was left behind.");
    }

    /// Compare one coarse DEM step with two unequal acoustic intervals about the same reference point.
    void checkWeightedReaction(const fs::path& output, bool moving)
    {
        constexpr Real k_coarseStep = 0.003;
        // The initial acoustic CFL bound uses a positive sound speed and the initial fluid speed.
        constexpr Real k_firstStep = 0.6 * k_smoothingLength / (k_soundSpeed + k_initialFluidSpeed);
        constexpr Real k_secondStep = k_coarseStep - k_firstStep;
        static_assert(k_secondStep > 0 && k_secondStep < k_firstStep);

        CouplingProbe fine(output / "fine", moving, 1);
        fine.configurePlate({}, true, k_spacing); // An off-center fluid column also exercises torque.
        const auto advance = [&](Real interval)
        {
            fine.setTimeStep(interval);
            fine.addSteps(1);
            fine.run();
            const auto& result = fine.result();
            require(result.wallLoads_.size() == 1 && isNearlyEqual(result.acceptedTime_, fine.time()),
                    "The reference DEM interval must end on an acoustic endpoint.");
            return result.wallLoads_.front();
        };
        const auto first = advance(k_firstStep);
        const auto second = advance(k_secondStep);
        require(isNearlyEqual(second.wallMotionTime_, first.sampleTime_) &&
                    !isNearlyEqual(first.force_, second.force_) && !isNearlyEqual(first.torque_, second.torque_),
                "The reference intervals must exercise two distinct wall reactions.");

        CouplingProbe coarse(output / "coarse", moving, 1);
        coarse.configurePlate({}, true, k_spacing);
        coarse.setTimeStep(k_coarseStep);
        coarse.addSteps(1);
        coarse.run();
        const auto& result = coarse.result();
        require(result.wallLoads_.size() == 1 && isNearlyEqual(result.acceptedTime_, fine.time()),
                "The coarse DEM interval ended before the last acoustic substep.");
        const auto& load = result.wallLoads_.front();
        const auto plate = coarse.appliedWallState();
        const Vec3 impulse = first.force_ * k_firstStep + second.force_ * k_secondStep;
        const Vec3 torqueShift = cross(second.torqueCenter_ - first.torqueCenter_, second.force_);
        require(!moving || normSquared(torqueShift) > 0, "The translating plate did not change the torque reference.");
        const Vec3 angularImpulse = first.torque_ * k_firstStep + (second.torque_ + torqueShift) * k_secondStep;
        const Vec3 plateAngularImpulse = angularImpulse + cross(first.torqueCenter_ - plate.position_, impulse);
        require(isNearlyEqual(load.force_ * k_coarseStep, impulse) &&
                    isNearlyEqual(load.torque_ * k_coarseStep, angularImpulse) &&
                    isNearlyEqual((plate.force_ - k_externalForce) * k_coarseStep, impulse) &&
                    isNearlyEqual((plate.torque_ - k_externalTorque) * k_coarseStep, plateAngularImpulse),
                "A coarse DEM step lost linear or angular impulse from an acoustic substep.");
    }

    /// Preserve the open wall interval when reinitializing at a completed DEM endpoint.
    void checkFreePlateContinuation(const fs::path& output, Real timeStep, std::size_t splitStep, std::size_t totalSteps)
    {
        CouplingProbe continuous(output / "continuous", false, 1);
        continuous.configurePlate({}, false);
        continuous.setTimeStep(timeStep);
        continuous.addSteps(totalSteps);
        continuous.run();
        const auto& expected = continuous.levelSetParticles().host(k_wallRow);
        require(expected.inverseMass() > 0 && expected.position().y < k_wallCenter.y &&
                    !continuous.result().wallLoads_.empty(),
                "The free plate fixture did not exercise moving-wall feedback.");

        const auto compare = [&](const CouplingProbe& solver, Real timeOrigin)
        {
            const auto& actual = solver.levelSetParticles().host(k_wallRow);
            require(isNearlyEqual(actual.position(), expected.position()) &&
                        isNearlyEqual(actual.velocity(), expected.velocity()) &&
                        isNearlyEqual(actual.orientation(), expected.orientation()) &&
                        isNearlyEqual(actual.angularVelocity(), expected.angularVelocity()) &&
                        isNearlyEqual(actual.force(), expected.force()) &&
                        isNearlyEqual(actual.torque(), expected.torque()),
                    "Splitting the run changed the free plate trajectory or reaction.");
            requireEqualResults(solver.result(), continuous.result(), timeOrigin);
        };

        CouplingProbe split(output / "split", false, 1);
        split.configurePlate({}, false);
        split.setTimeStep(timeStep);
        split.addSteps(splitStep);
        split.run();
#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        CouplingProbe resumed(output / "resumed", false, 1);
        resumed.configureResume(output / "split" / "checkpoint/restart.fstart", totalSteps - splitStep);
        resumed.run();
        compare(resumed, split.time());
#endif
        split.addSteps(totalSteps - splitStep);
        split.run();
        compare(split, 0);
    }

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
    /// The shared scene must index only complete pairs, relative to each series file.
    void checkCoupledVisualization(const fs::path& output)
    {
        CouplingProbe solver(output, false, 1);
        solver.configure();
        solver.setAnimationOutputIntervalSteps(3);
        solver.addSteps(3);
        solver.run();

        const auto visualization = output / "visualization";
        const auto dem = visualization / "dem";
        const auto sph = visualization / "sph";
        fs::copy_file(dem / "step_000000000000.vtkhdf", dem / "step_000000000001.vtkhdf");
        fs::copy_file(sph / "step_000000000000.vtkhdf", sph / "step_000000000002.vtkhdf");
        solver.addSteps(3);
        solver.run();

        const auto scene = test::readAnimationScene(visualization);
        solver.run();
        require(test::readAnimationScene(visualization) == scene,
                "A run with no remaining steps must not duplicate the coupled scene readers.");
        require(scene.find("dem/geometry.vtkhdf") != std::string::npos &&
                    scene.find("dem/dem.vtkhdf.series") != std::string::npos &&
                    scene.find("sph/sph.vtkhdf.series") != std::string::npos,
                "The coupled scene must refer to the DEM geometry and both population series.");
        const auto series = test::readOutputText(dem / "dem.vtkhdf.series");
        const auto first = series.find("\"step_000000000000.vtkhdf\"");
        const auto middle = series.find("\"step_000000000003.vtkhdf\"");
        const auto last = series.find("\"step_000000000006.vtkhdf\"");
        require(series == test::readOutputText(sph / "sph.vtkhdf.series") &&
                    first < middle && middle < last && last != std::string::npos &&
                    series.find("step_000000000001") == std::string::npos &&
                    series.find("step_000000000002") == std::string::npos,
                "The series must use matching sibling filenames and times, excluding unpaired frames.");
        const auto frame = sph / "step_000000000006.vtkhdf";
        const outputDetail::File file{H5Fopen(frame.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        const outputDetail::Dataset step{H5Dopen2(file.id(), "/VTKHDF/FieldData/dem_step", H5P_DEFAULT)};
        const outputDetail::DataSpace space{H5Dget_space(step.id())};
        std::int64_t savedStep{};
        require(H5Sget_simple_extent_npoints(space.id()) == 1 &&
                    H5Dread(step.id(), H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &savedStep) >= 0 &&
                    savedStep == 6,
                "The SPH frame must store the DEM step from its filename, independent of output cadence.");
    }

    /// Identifies the SPH sidecar referenced from a checked main archive.
    class CheckpointPair
    {
    public:
        std::string id_;
        fs::path sidecar_;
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
        const auto expectedSidecar = directory / pair.sidecar_.filename();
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
        fs::copy_file(differentPair.sidecar_, expectedSidecar);
        checkRejected("A sidecar from a different checkpoint must fail before publishing DEM state.");
        fs::copy_file(pair.sidecar_, expectedSidecar, fs::copy_options::overwrite_existing);
        {
            const outputDetail::File file{H5Fopen(expectedSidecar.string().c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
            const outputDetail::Attribute attribute{H5Aopen(file.id(), "dem_step", H5P_DEFAULT)};
            const auto wrongStep = static_cast<std::int64_t>(step + 1);
            require(H5Awrite(attribute.id(), H5T_NATIVE_INT64, &wrongStep) >= 0, "Could not change the sidecar step.");
        }
        checkRejected("A sidecar with an incorrect DEM step must fail before publishing DEM state.");
        fs::copy_file(pair.sidecar_, expectedSidecar, fs::copy_options::overwrite_existing);
        retry.loadFastStart(brokenMain);
        require(retry.stepIndex() == 0 && retry.time() == 0 && retry.levelSetParticles().size() == 2,
                "A rejected checkpoint must leave the solver reusable for a valid pair.");
    }

    /// Fails an extension write while retaining the committed coupled archive in place.
    void checkCheckpointPublicationFailure(const fs::path& output, const fs::path& checkpoint)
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
        writer.setOutputDirectory(output.string());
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

    /// Compares a restored solver with uninterrupted execution across an open coupling interval.
    void checkFastStart(const fs::path& output, bool prescribedMotion, std::size_t splitStep, Real surfaceTension = 0)
    {
        constexpr std::size_t totalSteps = 240;
        const auto correction = prescribedMotion ? KernelCorrection::Linear : KernelCorrection::None;
        CouplingProbe continuous(output / "continuous", prescribedMotion, 1, correction);
        continuous.configurePlate({}, true, 0, surfaceTension);
        continuous.addSteps(totalSteps);
        continuous.run();
        require(fs::is_regular_file(output / "continuous/visualization/sph/step_000000000000.vtkhdf"),
                "The first coupled step did not record the initial fluid frame.");

        const auto firstOutput = output / "first";
        CouplingProbe first(firstOutput, prescribedMotion, 1, correction);
        first.configurePlate({}, true, 0, surfaceTension);
        first.addSteps(splitStep);
        first.run();
        const auto checkpoint = firstOutput / "checkpoint/restart.fstart";
        require(fs::is_regular_file(checkpoint), "The successful coupled run did not publish restart.fstart.");
        require(!fs::exists(firstOutput / "SPHDEM.fstart"),
                "A new coupled run wrote the legacy checkpoint name.");
        require(first.result().acceptedTime_ < first.time(),
                "The split endpoint did not exercise a carried acoustic phase.");
        const auto pair = readCheckpointPair(checkpoint, splitStep);
        if (surfaceTension > 0)
        {
            const outputDetail::File file{H5Fopen(pair.sidecar_.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
            SPHFastStartData saved;
            readSPHFastStart(saved, FastStartFile{file.id()});
            const auto& native = saved.backend_;
            require(native.config_.defaultProperties_.surfaceTension_ == surfaceTension &&
                        native.properties_.surfaceTension_ == surfaceTension && native.advectionElapsed_ > 0 &&
                        std::any_of(native.fluid_.begin(), native.fluid_.end(),
                                    [](const auto& row) { return normSquared(row.previousSurfaceTensionForce_) > 0; }),
                    "The checkpoint must preserve the active surface tension and its nonzero force history.");
        }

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
        writeLegacyCheckpoint(legacyArchive, checkpoint, pair.sidecar_);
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
            const auto continuousMain = output / "continuous/checkpoint/restart.fstart";
            const auto differentPair = readCheckpointPair(continuousMain, totalSteps);
            checkInvalidCheckpointPairs(output / "invalid-pair", checkpoint, pair, differentPair, splitStep);

            // A selected older layout and the current checkpoint must both survive a failed replacement.
            const auto imported = firstOutput / "restart.fstart";
            fs::copy_file(continuousMain, imported);
            fs::copy_file(differentPair.sidecar_, firstOutput / differentPair.sidecar_.filename());
            checkCheckpointPublicationFailure(firstOutput, imported);
            require(readCheckpointPair(imported, totalSteps).id_ == differentPair.id_,
                    "Output cleanup removed the selected main archive or its sidecar.");
            require(readCheckpointPair(checkpoint, splitStep).id_ == pair.id_,
                    "A failed publication replaced the previous committed checkpoint pair.");
        }

        CouplingProbe resumed(firstOutput, prescribedMotion, 1);
        resumed.configureResume(checkpoint, totalSteps - splitStep);
        resumed.run();
        require(resumed.externalEvaluationCount() == totalSteps - splitStep + 1,
                "The resumed run did not evaluate one load at initialization and one per completed step.");
        const auto actualWall = resumed.appliedWallState();
        const auto expectedWall = continuous.appliedWallState();
        require(resumed.stepIndex() == totalSteps - splitStep &&
                    isNearlyEqual(resumed.time(), continuous.time() - first.time(), 1e-12, 0) &&
                    isNearlyEqual(actualWall.position_, expectedWall.position_) &&
                    isNearlyEqual(actualWall.force_, expectedWall.force_) &&
                    isNearlyEqual(actualWall.torque_, expectedWall.torque_),
                "The restored DEM trajectory or wall reaction differs from the uninterrupted live solver.");
        requireEqualResults(resumed.result(), continuous.result(), first.time());
        require(fs::is_regular_file(firstOutput / "visualization/dem/step_000000000000.vtkhdf") &&
                    fs::is_regular_file(firstOutput / "visualization/sph/step_000000000000.vtkhdf"),
                "The coupled continuation did not write the DEM and fluid initial frames.");
        const auto resumedPair = readCheckpointPair(checkpoint, totalSteps - splitStep);
        require(resumedPair.id_ != pair.id_ && !fs::exists(pair.sidecar_),
                "A successful same-directory continuation must replace the previous checkpoint generation.");

        CouplingProbe reloaded(output / "reloaded", prescribedMotion, 1);
        reloaded.configureResume(checkpoint, 1);
        reloaded.run();
        require(reloaded.stepIndex() == 1 && reloaded.time() == k_demTimeStep &&
                    fs::is_regular_file(output / "reloaded/visualization/sph/step_000000000000.vtkhdf"),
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
        checkGravityStartup("gravity-startup");
        checkAcousticEndpoint("acoustic-endpoint");
        checkCapillaryExchange("capillary-window");
        checkInvalidJets("invalid-jets");
        checkJetVelocityConditions("jet-velocity");
        checkJetVelocityConditions("jet-velocity-capillary", 0.072);
        checkColumnWithJet("column-with-jet");
        checkInitialWallVelocity("initial-wall-velocity");
        // Stop before and exactly at the first 19-step exchange, then inside a run with multiple SPH substeps.
        checkFreePlateContinuation("free-plate-open", k_demTimeStep, 18, 40);
        checkFreePlateContinuation("free-plate-aligned", k_demTimeStep, 19, 40);
        checkFreePlateContinuation("free-plate-substeps", 0.0025, 2, 4);
        checkWeightedReaction("weighted-fixed", false);
        checkWeightedReaction("weighted-moving", true);
        checkCoupling("DEM-fixed", false);
        checkCoupling("DEM-moving", true);
#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        checkCoupledVisualization("visualization-pairs");
        checkEmptyJetCheckpoint("checkpoint-empty-jet");
        checkEmptyJetCheckpoint("checkpoint-empty-jet-capillary", 0.072);
        checkFastStart("checkpoint-fixed", false, 1);
        checkFastStart("checkpoint-moving", true, 23);
        checkFastStart("checkpoint-surface-tension", true, 23, 0.072);
#endif
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
