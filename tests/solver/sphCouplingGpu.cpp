/// @file sphCouplingGpu.cpp
#include "../sph/TemporaryWorkingDirectory.h"

#include "data/CudaStatus.h"
#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
#include "data/FastStart.h"
#endif
#include "geometry/types/myLevelsetGeometry.h"
#include "sph/output/SPHOutput.h"
#include "sph/solver/SPHDEMSolver.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fundem::test
{
    /// Prescribe the same analytic trajectory as the host callback on DEM row zero.
    void launchPrescribePlate(const DEMParticleMotionDevice<LevelSetParticleStorage>& walls,
                              const WallMotion& motion,
                              cudaStream_t stream);

    /// Add independent external force and torque before the GPU coupling callback.
    void launchLoadPlate(const DEMParticleStatesDevice<LevelSetParticleStorage>& walls,
                         const Vec3& force,
                         const Vec3& torque,
                         cudaStream_t stream);
}

namespace
{
    namespace fs = std::filesystem;
    using namespace fundem;

    constexpr Real k_spacing = 0.05;
    constexpr Real k_density = 1000;
    constexpr Real k_mass = k_density * k_spacing * k_spacing * k_spacing;
    constexpr Vec3 k_wallCenter{0, -0.05, 0};
    constexpr Vec3 k_leftCenter{-0.25, -0.05, 0};
    constexpr Vec3 k_rightCenter{0.25, -0.05, 0};
    constexpr Real k_coarseStep = 0.003;
    constexpr std::size_t k_steps = 8;
    constexpr std::size_t k_plateSteps = 36;
    constexpr Real k_plateStep = 0.0015;
    constexpr Vec3 k_externalForce{1, 2, 3};
    constexpr Vec3 k_externalTorque{0.25, 0.5, -0.75};
    constexpr std::size_t k_sortInterval = 100;
    constexpr std::size_t k_continuationSteps = 4;

    enum class Scene
    {
        Fluid,
        FastTailParticle,
        FastTailMultipleGroups,
        FixedWall,
        SplitFloor,
        FreePlate,
        PrescribedPlate,
        TwoFreePlates,
        FixedAndFreePlates,
        LoadedPlate,
        DelayedJet,
        CapillaryJets,
        JetPlate,
        SeparateDrops,
        SurfaceTension
    };

    /// Reports the first violated fixture invariant.
    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    /// A non-identity pose at step zero exercises the order of prescription and wall sampling.
    WallMotion prescribedMotion(Real time)
    {
        constexpr Vec3 k_velocity{0.25, 0, 0};
        constexpr Vec3 k_angularVelocity{0, 0, 1.5};
        return {k_wallCenter + time * k_velocity,
                Quaternion::fromUnitAxisAngle({0, 0, 1}, 0.005 + time * k_angularVelocity.z),
                k_velocity,
                k_angularVelocity};
    }

    /// Drives the public solver lifecycle and counts the actual device load evaluations.
    class Column final : public SPHDEMSolver
    {
    public:
        /// Selects execution and output independently of the model so checkpoints can be loaded directly.
        Column(const fs::path& output, DEMExecutionMode mode, Scene scene, KernelCorrection correction)
            : scene_(scene), correction_(correction)
        {
            if (mode == DEMExecutionMode::Gpu)
            {
                setExecutionGpu(0);
            }
            else
            {
                setExecutionCpu(1);
            }
            setOutputDirectory(output.string());
            const bool sorts = scene == Scene::SplitFloor || scene == Scene::DelayedJet || scene == Scene::CapillaryJets;
            setAnimationOutputIntervalSteps(sorts ? k_sortInterval : k_steps);
        }

        using DEMSolver::addSteps;
        using DEMSolver::setTimeStep;
        using DEMSolver::stepIndex;
        using DEMSolver::time;
        using SPHDEMSolver::step;

        /// A converging flow excites pressure in free flight. Its offset from the plate center produces a torque.
        void configure() override
        {
            setDomain(Vec3{-1}, Vec3{1});
            setGravity({0, -9.81, 0});
            if (scene_ == Scene::SeparateDrops)
            {
                setGravity({});
                setTimeStep(0.001);
                setFluidConfig({Vec3{-1}, Vec3{1}, {k_spacing, 1.3 * k_spacing, k_density, 20, 0.001, 0.072}, 2});
                // Mirror two asymmetric drops so that correcting the combined force would hide a bug.
                for (const int sign : {-1, 1})
                {
                    for (int i = 0; i < 10; ++i)
                    {
                        for (int j = 0; i + j < 10; ++j)
                        {
                            for (int k = 0; i + j + k < 10; ++k)
                            {
                                const Vec3 point = (sign * k_spacing) * Vec3{4.0 + i, 0.5 + j, 0.5 + k};
                                add(FluidParticleInput{point, {}, k_mass, k_density, {}});
                            }
                        }
                    }
                }
                return;
            }
            const bool splitFloor = scene_ == Scene::SplitFloor;
            const bool moving = scene_ == Scene::FreePlate || scene_ == Scene::PrescribedPlate ||
                                scene_ == Scene::TwoFreePlates || scene_ == Scene::FixedAndFreePlates ||
                                scene_ == Scene::LoadedPlate;
            // Cap advection at 0.25 h / 20 = 0.8125 ms so each 1 ms exchange commits a position update.
            const bool jets = scene_ == Scene::DelayedJet || scene_ == Scene::CapillaryJets;
            setTimeStep(splitFloor || jets ? 0.001 : k_coarseStep);
            Real referenceVelocity = splitFloor || jets ? 20 : 2;
            if (moving)
            {
                // Prescribed motion spans several acoustic substeps. A loaded plate spans several DEM steps.
                referenceVelocity = 1;
                setTimeStep(scene_ == Scene::PrescribedPlate ? k_coarseStep
                            : scene_ == Scene::LoadedPlate   ? 0.0005
                                                             : k_plateStep);
            }
            const Real tension = scene_ == Scene::SurfaceTension || scene_ == Scene::CapillaryJets ? 0.072 : 0;
            setFluidConfig({Vec3{-1},
                            Vec3{1},
                            {k_spacing, 1.3 * k_spacing, k_density, 20, 0.001, tension},
                            referenceVelocity,
                            correction_});
            if (scene_ == Scene::FastTailParticle || scene_ == Scene::FastTailMultipleGroups)
            {
                // Cover a single strided group and a partial group just beyond the single-pass limit.
                const bool multipleGroups = scene_ == Scene::FastTailMultipleGroups;
                const int stationaryCount = multipleGroups ? 2048 : 640;
                setGravity({});
                setTimeStep(0.0001);
                for (int row = 0; row < stationaryCount; ++row)
                {
                    const Vec3 point = multipleGroups
                        ? Vec3{row % 16 - 15.5, row / 16 % 16 + 0.5, row / 256 + 0.5}
                        : Vec3{row % 10 + 0.5, row / 10 % 8 + 0.5, row / 80 + 0.5};
                    add(FluidParticleInput{k_spacing * point, {}, k_mass, k_density, {}});
                }
                add(FluidParticleInput{{0.7, 0, 0}, {18, 0, 0}, k_mass, k_density, {}});
                return;
            }
            if (scene_ == Scene::JetPlate)
            {
                // Aim an initially dry, delayed jet off-center at a free plate.
                setTimeStep(0.0005);
                addPlates(false);
                add(FluidJet{{0.05, 0.075, 0}, {0, -1, 0}, k_spacing, 2.5, 0.006, 0.12});
                return;
            }
            if (scene_ == Scene::FixedWall || scene_ == Scene::SurfaceTension || moving || splitFloor)
            {
                addPlates(splitFloor);
            }
            if (jets)
            {
                // Five points per disk. Start at 6 ms and release one disk every 20 ms from 16 ms.
                add(FluidJet{{0.45, 0.25, 0}, {-4, 3, 0}, k_spacing, 2.5, 0.006,
                             scene_ == Scene::DelayedJet ? 0.12 : 0.20});
                if (scene_ == Scene::DelayedJet)
                {
                    return;
                }
                // This second source starts immediately and crosses the outlet every 40 ms from 20 ms.
                add(FluidJet{{0, -0.4, 0}, {0, 0, -1}, k_spacing, 1.25, 0, 0.24});
            }
            const int halfWidth = splitFloor ? 5 : 2;
            const int height = splitFloor ? 10 : 3;
            for (int z = -halfWidth; z < halfWidth; ++z)
            {
                for (int y = 0; y < height; ++y)
                {
                    for (int x = -halfWidth; x < halfWidth; ++x)
                    {
                        const Vec3 position = moving
                                                  ? k_spacing * Vec3{x + 0.5, y + 0.5, z + 0.5} + Vec3{k_spacing, 0, 0}
                                                  : k_spacing * Vec3{x + 1.5, y + 0.5, z + 0.5};
                        const Vec3 velocity{moving ? 0 : -0.01 * (x + 0.5), -0.1, 0};
                        add(FluidParticleInput{position, velocity, k_mass, k_density, {}});
                    }
                }
            }
        }

        /// Observe only the six state fields after a completed step, outside the coupling path.
        LevelSetParticle observePlate(std::size_t row) const
        {
            auto plate = levelSetParticles().host(row);
            if (executionMode() == DEMExecutionMode::Gpu)
            {
                const auto device = levelSetParticles()
                                        .device<PointMass::PositionField,
                                                PointMass::VelocityField,
                                                RigidBody::OrientationField,
                                                RigidBody::AngularVelocityField,
                                                PointMass::ForceField,
                                                RigidBody::TorqueField>();
                const auto read = [&](auto& value, const auto* column)
                {
                    throwOnCudaError(cudaMemcpyAsync(
                        &value, column + row, sizeof(value), cudaMemcpyDeviceToHost, cudaStreamPerThread));
                };
                read(plate.*PointMass::k_positionMember, device.fieldData<PointMass::PositionField>());
                read(plate.*PointMass::k_velocityMember, device.fieldData<PointMass::VelocityField>());
                read(plate.*RigidBody::k_orientationMember, device.fieldData<RigidBody::OrientationField>());
                read(plate.*RigidBody::k_angularVelocityMember, device.fieldData<RigidBody::AngularVelocityField>());
                read(plate.*PointMass::k_forceMember, device.fieldData<PointMass::ForceField>());
                read(plate.*RigidBody::k_torqueMember, device.fieldData<RigidBody::TorqueField>());
                throwOnCudaError(cudaStreamSynchronize(cudaStreamPerThread));
            }
            return plate;
        }

        /// Checks dispatch and actual host rows only after the device results have been downloaded.
        void checkDownload(DEMExecutionMode mode, std::size_t runCount = 1) const
        {
            require(state() == DEMSolverState::Configurating &&
                        gpuEvaluations_ == (mode == DEMExecutionMode::Gpu ? stepIndex() + runCount : 0),
                    "Unexpected GPU load evaluation count or missing solver finalization.");
            const auto& loads = result().wallLoads_;
            if (scene_ == Scene::Fluid || scene_ == Scene::DelayedJet || scene_ == Scene::CapillaryJets)
            {
                require(loads.empty(), "A wall-free run produced wall reactions.");
                return;
            }
            const bool splitFloor = scene_ == Scene::SplitFloor;
            const auto& unbound = levelSetParticles().host(splitFloor ? 1 : 0);
            require(unbound.force() == Vec3{} && unbound.torque() == Vec3{},
                    "An unbound DEM row received a fluid reaction.");
            const auto checkPlate = [&](const WallLoad& load, const Vec3& center, std::size_t row)
            {
                const auto& plate = levelSetParticles().host(row);
                require(plate.position() == center && load.torqueCenter_ == center && norm(load.force_) > 1.e-6 &&
                            norm(load.torque_) > 1.e-8 && norm(plate.force() - load.force_) < 1.e-10 &&
                            norm(plate.torque() - load.torque_) < 1.e-10,
                        "The bound DEM row did not receive its nonzero reaction.");
                require(load.sampleTime_ == result().acceptedTime_ && load.wallMotionTime_ < load.sampleTime_,
                        "The fixed-wall sample is outside its coupling interval.");
            };
            if (splitFloor)
            {
                require(loads.size() == 2 && norm(loads[0].force_ - loads[1].force_) > 1.e-6,
                        "The offset column must load the two plates differently.");
                checkPlate(loads[0], k_rightCenter, 2);
                checkPlate(loads[1], k_leftCenter, 0);
            }
            else
            {
                require(loads.size() == 1, "Expected one fixed-wall reaction.");
                checkPlate(loads.front(), k_wallCenter, 1);
            }
        }

    private:
        /// Drive a plate independently of the reaction force.
        void applyPrescribedMotionCpu(const DEMParticleMotionHost<Sphere>&,
                                      const DEMParticleMotionHost<LevelSetParticle>& walls,
                                      std::size_t) override
        {
            if (scene_ == Scene::PrescribedPlate)
            {
                const auto motion = prescribedMotion(time());
                const auto row = walls[0];
                row.position_ = motion.position_;
                row.orientation_ = motion.orientation_;
                row.velocity_ = motion.linearVelocity_;
                row.angularVelocity_ = motion.angularVelocity_;
            }
        }

        /// Write the same prescribed pose directly to the device before SPH samples it.
        void applyPrescribedMotionGpu(const DEMParticleMotionDevice<SphereStorage>&,
                                      const DEMParticleMotionDevice<LevelSetParticleStorage>& walls,
                                      const std::size_t*,
                                      cudaStream_t stream) override
        {
            if (scene_ == Scene::PrescribedPlate)
            {
                test::launchPrescribePlate(walls, prescribedMotion(time()), stream);
            }
        }

        /// Apply a nonzero load independent of gravity and the SPH reaction.
        void applyExternalLoadsCpu(const DEMParticleStatesHost<Sphere>&,
                                   const DEMParticleStatesHost<LevelSetParticle>& walls,
                                   const SphereRelatedInteractionStorage&,
                                   const SphereRelatedInteractionStorage&,
                                   const LevelSetInteractionStorage&,
                                   std::size_t) override
        {
            if (scene_ == Scene::LoadedPlate)
            {
                walls[0].force_ += k_externalForce;
                walls[0].torque_ += k_externalTorque;
            }
        }

        /// Counts every CUDA evaluation, including the initialization at step zero.
        void applyExternalLoadsGpu(const DEMParticleStatesDevice<SphereStorage>&,
                                   const DEMParticleStatesDevice<LevelSetParticleStorage>& walls,
                                   const SphereRelatedInteractionStorage&,
                                   const SphereRelatedInteractionStorage&,
                                   const LevelSetInteractionStorage&,
                                   const std::size_t*,
                                   cudaStream_t stream) override
        {
            ++gpuEvaluations_;
            if (scene_ == Scene::LoadedPlate)
            {
                test::launchLoadPlate(walls, k_externalForce, k_externalTorque, stream);
            }
        }

        /// Binds the split floor in reverse order with one unbound row between its halves.
        void addPlates(bool splitFloor)
        {
            // The mixed pair spans multiple reduction chunks in each native wall table.
            // Both plates have a partial final chunk and use different DEM row indices.
            setWallSampling({}, scene_ == Scene::FixedAndFreePlates ? 0.02 : k_spacing);
            setWallLoadOutputEnabled(true);
            ParticleMaterial material;
            material.setDensity(k_density);
            material.setYoungModulus(20000);
            material.setPoissonRatio(0.25);
            const int materialIndex = add(material);
            levelset::BoxWall box(splitFloor ? Vec3{0.5, 0.1, 0.8} : Vec3{0.4, 0.1, 0.4});
            const bool fixed = splitFloor || scene_ == Scene::FixedWall || scene_ == Scene::SurfaceTension;
            box.buildLevelsetGrid(0.025, 4, fixed || scene_ == Scene::PrescribedPlate);
            LevelSetParticle plate;
            plate.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), add(box), materialIndex);
            if (!fixed)
            {
                if (scene_ == Scene::TwoFreePlates || scene_ == Scene::FixedAndFreePlates)
                {
                    // The moving owner comes first but maps to the last row. Keep a 50 mm gap.
                    auto left = plate;
                    left.setPosition({-0.225, -0.05, 0});
                    if (scene_ == Scene::FixedAndFreePlates)
                    {
                        left.setInfiniteMass();
                    }
                    add(left);
                    auto unbound = plate;
                    unbound.setInfiniteMass();
                    unbound.setPosition({0, 0.75, 0});
                    add(unbound);
                    plate.setPosition({0.225, -0.05, 0});
                    bindLevelSetWall(add(plate));
                    bindLevelSetWall(0);
                }
                else
                {
                    plate.setPosition(k_wallCenter);
                    bindLevelSetWall(add(plate), scene_ == Scene::PrescribedPlate);
                }
                return;
            }
            if (splitFloor)
            {
                plate.setPosition(k_leftCenter);
                add(plate);
            }
            plate.setPosition(splitFloor ? Vec3{0, 0.75, 0} : Vec3{-0.6, 0.6, 0.6});
            add(plate);
            plate.setPosition(splitFloor ? k_rightCenter : k_wallCenter);
            bindLevelSetWall(add(plate));
            if (splitFloor)
            {
                bindLevelSetWall(0);
            }
        }

        Scene scene_; ///< Wall and material selection.
        KernelCorrection correction_; ///< Gradient correction for fluid and wall interactions.
        std::size_t gpuEvaluations_{}; ///< Number of device load callbacks.
    };

    /// Accumulates a maximum without letting NaNs silently disappear in std::max.
    void updateMaximum(Real& maximum, Real error)
    {
        require(std::isfinite(error), "Nonfinite CPU/GPU difference.");
        maximum = std::max(maximum, std::abs(error));
    }

    /// Track published fields by original particle ID over one or more accepted snapshots.
    class CouplingErrors
    {
    public:
        /// Compare the fluid fields, wall loads and clocks relative to a common time origin.
        void include(const SPHCouplingResult& cpu,
                     const SPHCouplingResult& actual,
                     Real timeOrigin = 0,
                     std::size_t particleCount = 48,
                     std::size_t jetCount = 0)
        {
            require(cpu.fluid_.size() == particleCount && actual.fluid_.size() == cpu.fluid_.size() &&
                        cpu.wallLoads_.size() == actual.wallLoads_.size() && cpu.jetCount_ == jetCount &&
                        actual.jetCount_ == jetCount,
                    "SPH population mismatch.");
            updateMaximum(clock_, cpu.DEMEndpointTime_ - actual.DEMEndpointTime_ - timeOrigin);
            updateMaximum(clock_, cpu.acceptedTime_ - actual.acceptedTime_ - timeOrigin);
            updateMaximum(clock_, cpu.positionCommitTime_ - actual.positionCommitTime_ - timeOrigin);
            for (std::size_t id = 0; id < cpu.fluid_.size(); ++id)
            {
                const auto& a = cpu.fluid_[id];
                const auto& b = actual.fluid_[id];
                require(a.originalId_ == id && b.originalId_ == id && a.jetIndex_ == b.jetIndex_ &&
                            a.isJetInlet_ == b.isJetInlet_ && (jetCount != 0 || (b.jetIndex_ == -1 && !b.isJetInlet_)),
                        "A published particle lost its original ID, source jet or inlet flag.");
                require(a.density_ > 0 && b.density_ > 0, "The fluid density must stay positive.");
                updateMaximum(position_, norm(a.position_ - b.position_));
                updateMaximum(velocity_, norm(a.velocity_ - b.velocity_));
                updateMaximum(density_, a.density_ - b.density_);
                updateMaximum(pressure_, a.pressure_ - b.pressure_);
            }
            for (std::size_t owner = 0; owner < cpu.wallLoads_.size(); ++owner)
            {
                const auto& a = cpu.wallLoads_[owner];
                const auto& b = actual.wallLoads_[owner];
                updateMaximum(force_, norm(a.force_ - b.force_));
                updateMaximum(torque_, norm(a.torque_ - b.torque_));
                updateMaximum(clock_, a.wallMotionTime_ - b.wallMotionTime_ - timeOrigin);
                updateMaximum(clock_, a.sampleTime_ - b.sampleTime_ - timeOrigin);
            }
        }

        /// Report the largest discrepancy in each field and enforce the same limits for every scene.
        void check() const
        {
            std::cout << std::scientific << "max absolute errors (SI) position=" << position_
                      << " velocity=" << velocity_ << " density=" << density_ << " pressure=" << pressure_
                      << " force=" << force_ << " torque=" << torque_ << " time=" << clock_ << '\n';
            require(position_ < 1.e-10 && velocity_ < 1.e-9 && density_ < 1.e-7 && pressure_ < 5.e-5 &&
                        force_ < 1.e-7 && torque_ < 1.e-8 && clock_ < 1.e-12,
                    "The SPH result differs from the CPU reference.");
        }

    private:
        Real position_{}, velocity_{}, density_{}, pressure_{}, force_{}, torque_{}, clock_{};
    };

    /// Compare a single accepted snapshot.
    void compare(const SPHCouplingResult& cpu,
                 const SPHCouplingResult& actual,
                 Real timeOrigin = 0,
                 std::size_t particleCount = 48)
    {
        CouplingErrors errors;
        errors.include(cpu, actual, timeOrigin, particleCount);
        errors.check();
    }

    /// Per-owner trajectory, reaction and time-integrated impulse discrepancies.
    class PlateErrors
    {
    public:
        /// Check the DEM load after shifting the reaction torque to the current plate center.
        void include(const LevelSetParticle& cpu,
                     const LevelSetParticle& gpu,
                     const WallLoad& first,
                     const WallLoad& second,
                     Scene scene,
                     bool exchanged)
        {
            const auto checkLoad = [&](const LevelSetParticle& plate, const WallLoad& load)
            {
                const Vec3 force = scene == Scene::LoadedPlate ? k_externalForce : Vec3{};
                const Vec3 torque = scene == Scene::LoadedPlate ? k_externalTorque : Vec3{};
                const Vec3 shift = cross(load.torqueCenter_ - plate.position(), load.force_);
                require(norm(plate.force() - force - load.force_) < 1.e-10 &&
                            norm(plate.torque() - torque - load.torque_ - shift) < 1.e-10,
                        "A plate received a missing, duplicate or incorrectly shifted load.");
            };
            checkLoad(cpu, first);
            checkLoad(gpu, second);
            updateMaximum(position_, norm(cpu.position() - gpu.position()));
            updateMaximum(velocity_, norm(cpu.velocity() - gpu.velocity()));
            updateMaximum(
                orientation_,
                std::min(norm(cpu.orientation() - gpu.orientation()), norm(cpu.orientation() + gpu.orientation())));
            updateMaximum(spin_, norm(cpu.angularVelocity() - gpu.angularVelocity()));
            updateMaximum(center_, norm(first.torqueCenter_ - second.torqueCenter_));
            updateMaximum(force_, norm(first.force_ - second.force_));
            updateMaximum(torque_, norm(first.torque_ - second.torque_));
            if (exchanged)
            {
                // Integrate each published reaction once, taking its moment about the world origin.
                const auto accumulate = [](Vec3& impulse, Vec3& angularImpulse, const WallLoad& load)
                {
                    const Real duration = load.sampleTime_ - load.wallMotionTime_;
                    impulse += duration * load.force_;
                    angularImpulse += duration * (load.torque_ + cross(load.torqueCenter_, load.force_));
                };
                accumulate(cpuImpulse_, cpuAngularImpulse_, first);
                accumulate(gpuImpulse_, gpuAngularImpulse_, second);
                updateMaximum(impulse_, norm(cpuImpulse_ - gpuImpulse_));
                updateMaximum(angularImpulse_, norm(cpuAngularImpulse_ - gpuAngularImpulse_));
            }
        }

        /// Each active plate must be loaded independently throughout the comparison.
        void check(std::size_t owner) const
        {
            std::cout << std::scientific << "owner=" << owner << " position=" << position_
                      << " orientation=" << orientation_ << " velocity=" << velocity_ << " spin=" << spin_
                      << " center=" << center_ << " force=" << force_ << " torque=" << torque_
                      << " impulse=" << impulse_ << " angularImpulse=" << angularImpulse_ << '\n';
            require(norm(cpuImpulse_) > 1.e-6 && position_ < 1.e-10 && orientation_ < 1.e-10 && velocity_ < 1.e-9 &&
                        spin_ < 1.e-9 && center_ < 1.e-10 && force_ < 1.e-7 && torque_ < 1.e-8 && impulse_ < 1.e-8 &&
                        angularImpulse_ < 1.e-9,
                    "Plate trajectory or cumulative impulse mismatch.");
        }

    private:
        Vec3 cpuImpulse_{}, gpuImpulse_{}, cpuAngularImpulse_{}, gpuAngularImpulse_{};
        Real position_{}, velocity_{}, orientation_{}, spin_{}, center_{};
        Real force_{}, torque_{}, impulse_{}, angularImpulse_{};
    };

    /// Compare the initial state, each DEM endpoint and every published fluid exchange.
    void checkMotion(const fs::path& output, Scene scene)
    {
        std::cout << output.string() << '\n';
        const auto correction = scene == Scene::PrescribedPlate ? KernelCorrection::Linear : KernelCorrection::None;
        const bool pair = scene == Scene::TwoFreePlates || scene == Scene::FixedAndFreePlates;
        const std::size_t ownerCount = pair ? 2 : 1;
        Column cpu(output / "cpu", DEMExecutionMode::Cpu, scene, correction);
        Column gpu(output / "gpu", DEMExecutionMode::Gpu, scene, correction);
        for (auto* solver : {&cpu, &gpu})
        {
            solver->configure();
            solver->addSteps(k_plateSteps);
            solver->initialize();
            require(solver->result().wallLoads_.empty(), "A plate received a fluid reaction before step one.");
        }
        std::array<PlateErrors, 2> plates;
        CouplingErrors coupling;
        Real previousTime{};
        std::size_t exchanges{};
        for (std::size_t step = 0; step <= k_plateSteps; ++step)
        {
            if (step > 0)
            {
                cpu.step();
                gpu.step();
            }
            const auto& reference = cpu.result();
            const auto& actual = gpu.result();
            coupling.include(reference, actual);
            const bool exchanged = reference.acceptedTime_ > previousTime;
            if (exchanged)
            {
                for (const auto& load : reference.wallLoads_)
                {
                    require(load.wallMotionTime_ == previousTime && load.sampleTime_ == cpu.time(),
                            "A reaction does not cover the complete interval since the last exchange.");
                }
                previousTime = reference.acceptedTime_;
                ++exchanges;
            }
            const auto& cpuLoads = reference.wallLoads_;
            const auto& gpuLoads = actual.wallLoads_;
            require(cpuLoads.size() == (exchanges == 0 ? 0 : ownerCount), "Invalid number of wall reactions.");
            for (std::size_t owner = 0; owner < ownerCount; ++owner)
            {
                const std::size_t row = pair && owner == 0 ? 2 : 0;
                const auto host = cpu.observePlate(row);
                const auto device = gpu.observePlate(row);
                plates[owner].include(host,
                                      device,
                                      cpuLoads.empty() ? WallLoad{} : cpuLoads[owner],
                                      gpuLoads.empty() ? WallLoad{} : gpuLoads[owner],
                                      scene,
                                      exchanged);
                if (scene == Scene::PrescribedPlate)
                {
                    const auto motion = prescribedMotion(cpu.time());
                    require(norm(host.position() - motion.position_) < 1.e-12 &&
                                norm(host.orientation() - motion.orientation_) < 1.e-12 &&
                                norm(host.velocity() - motion.linearVelocity_) < 1.e-12 &&
                                norm(host.angularVelocity() - motion.angularVelocity_) < 1.e-12,
                            "The prescribed translation and rotation were not retained.");
                }
                if (scene == Scene::FixedAndFreePlates && owner == 1)
                {
                    require(host.position() == Vec3{-0.225, -0.05, 0} && host.orientation() == Quaternion::identity(),
                            "The fixed wall moved.");
                }
                if (scene == Scene::FreePlate)
                {
                    // Original 36-step CPU trajectory and its three advection windows.
                    require((reference.positionCommitTime_ == cpu.time()) == (step % 11 == 0),
                            "Unexpected position commit in the original plate case.");
                    if (step == 1)
                    {
                        require(std::abs(host.force().y + 11.511031669917569) < 1.e-7 &&
                                    std::abs(host.torque().z + 0.57555156068291247) < 1.e-8,
                                "The free plate lost the first off-center reaction.");
                    }
                    if (step == k_plateSteps)
                    {
                        require(std::abs(host.position().y + 0.065040635506868213) < 1.e-10 &&
                                    std::abs(host.angularVelocity().z + 0.045327844059419482) < 1.e-9,
                                "The original free plate trajectory changed.");
                    }
                }
            }
            if (pair)
            {
                for (auto* solver : {&cpu, &gpu})
                {
                    const auto unbound = solver->observePlate(1);
                    require(unbound.force() == Vec3{} && unbound.torque() == Vec3{}, "SPH loaded an unbound DEM row.");
                }
            }
        }
        require(exchanges == (scene == Scene::LoadedPlate ? k_plateSteps / 3 : k_plateSteps),
                "The motion fixture did not exercise the expected coupling cadence.");
        std::cout << "steps=" << k_plateSteps << " exchanges=" << exchanges << '\n';
        for (std::size_t owner = 0; owner < ownerCount; ++owner)
        {
            plates[owner].check(owner);
        }
        coupling.check();
        gpu.finalize();
        cpu.finalize();
    }

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
    /// Save one DEM step after the first exchange, then restore the held load and open advection window.
    void checkMovingContinuation(const fs::path& output, DEMExecutionMode writer, DEMExecutionMode reader)
    {
        std::cout << output.string() << '\n';
        constexpr std::size_t k_splitStep = 4;
        constexpr auto k_scene = Scene::LoadedPlate;
        Column first(output / "first", writer, k_scene, KernelCorrection::None);
        first.configure();
        first.addSteps(k_splitStep);
        first.run();
        require(first.result().acceptedTime_ > 0 && first.result().acceptedTime_ < first.time(),
                "The moving-wall checkpoint must contain a held reaction.");

        Column cpu(output / "cpu", DEMExecutionMode::Cpu, k_scene, KernelCorrection::None);
        cpu.configure();
        cpu.addSteps(k_plateSteps);
        cpu.initialize();
        for (std::size_t step = 0; step < k_splitStep; ++step)
        {
            cpu.step();
        }
        Column resumed(output / "resumed", reader, k_scene, KernelCorrection::None);
        resumed.loadFastStart(output / "first/checkpoint/restart.fstart");
        resumed.addSteps(k_plateSteps - k_splitStep);
        resumed.initialize();
        CouplingErrors coupling;
        PlateErrors plate;
        for (std::size_t step = k_splitStep; step <= k_plateSteps; ++step)
        {
            const Real previousTime = cpu.result().acceptedTime_;
            if (step > k_splitStep)
            {
                cpu.step();
                resumed.step();
            }
            const auto& reference = cpu.result();
            const auto& actual = resumed.result();
            coupling.include(reference, actual, first.time());
            require(reference.wallLoads_.size() == 1, "The free plate lost the held reaction.");
            const bool exchanged = reference.acceptedTime_ > previousTime;
            require(exchanged == (step % 3 == 0), "Unexpected exchange after loading the moving-wall checkpoint.");
            plate.include(cpu.observePlate(0),
                          resumed.observePlate(0),
                          reference.wallLoads_.front(),
                          actual.wallLoads_.front(),
                          k_scene,
                          exchanged);
        }
        plate.check(0);
        coupling.check();
        resumed.finalize();
        cpu.finalize();
    }
#endif

    /// A 3 ms DEM interval exceeds the 1.95 ms acoustic bound and eight intervals span multiple advection windows.
    void checkRun(const fs::path& output, Scene scene, KernelCorrection correction)
    {
        std::cout << output.string() << '\n';
        Column cpu(output / "cpu", DEMExecutionMode::Cpu, scene, correction);
        Column gpu(output / "gpu", DEMExecutionMode::Gpu, scene, correction);
        for (auto* solver : {&cpu, &gpu})
        {
            solver->configure();
            solver->addSteps(k_steps);
            solver->run();
            const auto& snapshot = solver->result();
            require(solver->stepIndex() == k_steps && snapshot.acceptedTime_ == solver->time() &&
                        snapshot.DEMEndpointTime_ == solver->time() && snapshot.positionCommitTime_ > 0 &&
                        snapshot.positionCommitTime_ <= snapshot.acceptedTime_,
                    "The multi-substep run failed to advance and commit the fluid.");
        }
        cpu.checkDownload(DEMExecutionMode::Cpu);
        gpu.checkDownload(DEMExecutionMode::Gpu);
        compare(cpu.result(), gpu.result());
        if (scene == Scene::SurfaceTension)
        {
            Column zero(output / "zero", DEMExecutionMode::Cpu, Scene::FixedWall, correction);
            zero.configure();
            zero.addSteps(k_steps);
            zero.run();
            Real velocityChange{};
            for (std::size_t i = 0; i < zero.result().fluid_.size(); ++i)
            {
                updateMaximum(velocityChange, norm(gpu.result().fluid_[i].velocity_ - zero.result().fluid_[i].velocity_));
            }
            require(velocityChange > 1.e-8, "Enabling surface tension had no measurable effect.");
        }

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        const auto checkpoint = output / "gpu" / "checkpoint/restart.fstart";
        require(fs::is_regular_file(checkpoint) &&
                    fs::is_regular_file(output / "gpu/visualization/sph" / sphAnimationFrameName(k_steps)),
                "The GPU run did not publish its checkpoint and scheduled fluid frame.");
        if ((scene == Scene::FixedWall && correction == KernelCorrection::Linear) || scene == Scene::SurfaceTension)
        {
            cpu.addSteps(2);
            cpu.run();
            for (const auto mode : {DEMExecutionMode::Cpu, DEMExecutionMode::Gpu})
            {
                const auto name = mode == DEMExecutionMode::Gpu ? "resumed-gpu" : "resumed-cpu";
                Column resumed(output / name, mode, scene, correction);
                resumed.loadFastStart(checkpoint);
                resumed.addSteps(2);
                resumed.run();
                resumed.checkDownload(mode);
                std::cout << name << '\n';
                compare(cpu.result(), resumed.result(), gpu.time());
            }
        }
#endif
    }

    /// Check both trajectories and the independent surface-force balance of the two liquid regions.
    void checkSeparateDrops()
    {
        std::cout << "separate-drops\n";
        Column cpu("drops-cpu", DEMExecutionMode::Cpu, Scene::SeparateDrops, KernelCorrection::None);
        Column gpu("drops-gpu", DEMExecutionMode::Gpu, Scene::SeparateDrops, KernelCorrection::None);
        for (auto* solver : {&cpu, &gpu})
        {
            solver->configure();
            solver->addSteps(k_steps);
            solver->run();
        }
        compare(cpu.result(), gpu.result(), 0, 440);
#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        FastStartData dem;
        SPHFastStartData saved;
        readFastStartFile(dem, "drops-gpu/checkpoint/restart.fstart", [&](const auto& file, const auto&)
        {
            readSPHFastStart(saved, file);
        }, "sph");
        for (const int sign : {-1, 1})
        {
            Vec3 total{};
            Real sumOfMagnitudes{};
            for (const auto& row : saved.backend_.fluid_)
            {
                if (sign * row.position_.x > 0)
                {
                    total += row.previousSurfaceTensionForce_;
                    sumOfMagnitudes += norm(row.previousSurfaceTensionForce_);
                }
            }
            require(sumOfMagnitudes > 0 && norm(total) < 1.e-12 * sumOfMagnitudes,
                    "One isolated liquid region acquired a net surface force.");
        }
#endif
    }

    /// Check outlet event times and particle identities independently of the CPU/GPU comparison.
    void checkJetSchedule(const SPHCouplingResult& snapshot, Scene scene, std::size_t step)
    {
        const bool mixed = scene == Scene::CapillaryJets;
        const std::size_t initialCount = mixed ? 48 : 0;
        const std::size_t layerCount = mixed ? 10 : 6;
        const std::size_t firstReleased = step < 16 ? 0 : std::min(layerCount, 1 + (step - 16) / 20);
        const std::size_t secondReleased = mixed && step >= 20 ? 1 + (step - 20) / 40 : 0;
        const std::size_t firstCreated = step < 6 ? 0 : std::min(layerCount, firstReleased + 4);
        const std::size_t secondCreated = mixed ? std::min(std::size_t{6}, secondReleased + 4) : 0;
        require(snapshot.fluid_.size() == initialCount + 5 * (firstCreated + secondCreated),
                "The inlet created an incorrect number of particles.");
        std::array<std::size_t, 2> counts{};
        for (const auto& row : snapshot.fluid_)
        {
            if (row.originalId_ < initialCount)
            {
                require(row.jetIndex_ == -1 && !row.isJetInlet_, "An initial particle became an inlet particle.");
                continue;
            }
            require(row.jetIndex_ == 0 || (mixed && row.jetIndex_ == 1), "An emitted particle lost its source.");
            const auto released = row.jetIndex_ == 0 ? firstReleased : secondReleased;
            const auto ordinal = counts[row.jetIndex_]++;
            require(row.isJetInlet_ == (ordinal >= 5 * released), "A jet layer crossed the outlet at the wrong time.");
            if (row.isJetInlet_)
            {
                const Vec3 prescribed = row.jetIndex_ == 0 ? Vec3{-2, 1.5, 0} : Vec3{0, 0, -1.25};
                require(norm(row.velocity_ - prescribed) < 1.e-9, "A sorted inlet row lost its prescribed velocity.");
            }
        }
        require(counts[0] == 5 * firstCreated && counts[1] == 5 * secondCreated, "Jet populations were mixed.");
    }

    /// Compare each endpoint, including an empty interval, all delayed releases and injection after reordering.
    void checkJets(const fs::path& output, Scene scene)
    {
        constexpr std::size_t k_totalSteps = 130;
        const bool mixed = scene == Scene::CapillaryJets;
        const std::size_t jetCount = mixed ? 2 : 1;
        std::cout << output.string() << '\n';
        Column cpu(output / "cpu", DEMExecutionMode::Cpu, scene, KernelCorrection::None);
        Column gpu(output / "gpu", DEMExecutionMode::Gpu, scene, KernelCorrection::None);
        for (auto* solver : {&cpu, &gpu})
        {
            solver->configure();
            solver->addSteps(k_totalSteps);
            solver->initialize();
        }
        CouplingErrors errors;
        for (std::size_t step = 0; step <= k_totalSteps; ++step)
        {
            if (step > 0)
            {
                cpu.step();
                gpu.step();
            }
            const auto& reference = cpu.result();
            const auto& actual = gpu.result();
            errors.include(reference, actual, 0, reference.fluid_.size(), jetCount);
            checkJetSchedule(actual, scene, step);
        }
        errors.check();
        gpu.finalize();
        cpu.finalize();

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        // At step 4 the tank is empty. At step 103 both inlets are active and the first sort has completed.
        const std::size_t split = mixed ? k_sortInterval + 3 : 4;
        Column first(output / "first", DEMExecutionMode::Gpu, scene, KernelCorrection::None);
        first.configure();
        first.addSteps(split);
        first.run();
        checkJetSchedule(first.result(), scene, split);
        Column resumed(output / "resumed", DEMExecutionMode::Gpu, scene, KernelCorrection::None);
        resumed.loadFastStart(output / "first/checkpoint/restart.fstart");
        resumed.addSteps(k_totalSteps - split);
        resumed.run();
        resumed.checkDownload(DEMExecutionMode::Gpu);
        checkJetSchedule(resumed.result(), scene, k_totalSteps);
        std::cout << "GPU jet checkpoint at step " << split << '\n';
        CouplingErrors restored;
        restored.include(cpu.result(), resumed.result(), first.time(), cpu.result().fluid_.size(), jetCount);
        restored.check();
#endif
    }

    /// Read a newly injected population on a held DEM step before any other device synchronization.
    void checkJetPlate()
    {
        std::cout << "Delayed jet onto a free plate" << '\n';
        constexpr std::size_t k_totalSteps = 108;
        constexpr std::size_t k_startStep = 12;
        constexpr std::size_t k_firstRelease = 32;
        Column cpu("jet-plate-cpu", DEMExecutionMode::Cpu, Scene::JetPlate, KernelCorrection::None);
        Column gpu("jet-plate-gpu", DEMExecutionMode::Gpu, Scene::JetPlate, KernelCorrection::None);
        for (auto* solver : {&cpu, &gpu})
        {
            solver->configure();
            solver->addSteps(k_totalSteps);
            solver->initialize();
        }
        CouplingErrors coupling;
        PlateErrors plate;
        Real previousSample{};
        Real heldDownwardForce{};
        for (std::size_t step = 1; step <= k_totalSteps; ++step)
        {
            cpu.step();
            gpu.step();
            // Leave the device snapshot dirty at 6 ms and 16 ms. A reader may first ask for it a step later.
            if (step == k_startStep || step == k_firstRelease)
            {
                continue;
            }
            const auto& actual = gpu.result();
            const auto& reference = cpu.result();
            coupling.include(reference, actual, 0, reference.fluid_.size(), 1);
            const auto body = gpu.observePlate(0);
            if (step < k_startStep)
            {
                require(actual.fluid_.empty() && actual.wallLoads_.empty() &&
                            body.force() == Vec3{} && body.torque() == Vec3{},
                        "The plate received a reaction before the delayed jet started.");
                continue;
            }
            require(actual.wallLoads_.size() == 1, "Missing jet reaction on the freely moving plate.");
            if (step == k_startStep + 1 || step == k_firstRelease + 1)
            {
                require(actual.acceptedTime_ < gpu.time() &&
                            actual.fluid_.size() == (step == k_startStep + 1 ? 20 : 25),
                        "The first read between exchanges missed a newly injected layer.");
            }
            const auto& load = actual.wallLoads_.front();
            if (actual.acceptedTime_ < gpu.time())
            {
                heldDownwardForce = std::max(heldDownwardForce, -load.force_.y);
            }
            plate.include(cpu.observePlate(0), body, reference.wallLoads_.front(), load, Scene::JetPlate,
                          reference.acceptedTime_ > previousSample);
            previousSample = reference.acceptedTime_;
        }
        require(heldDownwardForce > 1.e-4, "The jet never exerted a held downward force on the plate.");
        std::cout << "peak held downward force (N)=" << heldDownwardForce << '\n';
        plate.check(0);
        coupling.check();
        gpu.finalize();
        cpu.finalize();
#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        // An empty inlet still has a pending exchange and a moving wall at the checkpoint.
        constexpr std::size_t k_splitStep = 4;
        Column first("jet-plate-first", DEMExecutionMode::Gpu, Scene::JetPlate, KernelCorrection::None);
        first.configure();
        first.addSteps(k_splitStep);
        first.run();
        require(first.result().fluid_.empty(), "Expected an empty flow before jet activation.");
        Column resumed("jet-plate-resumed", DEMExecutionMode::Gpu, Scene::JetPlate, KernelCorrection::None);
        resumed.loadFastStart("jet-plate-first/checkpoint/restart.fstart");
        resumed.addSteps(k_totalSteps - k_splitStep);
        resumed.run();
        std::cout << "Delayed jet after a dry moving-wall checkpoint" << '\n';
        CouplingErrors restored;
        restored.include(cpu.result(), resumed.result(), first.time(), cpu.result().fluid_.size(), 1);
        restored.check();
#endif
    }

    /// Continue on the same GPU solver after the native sort and compare against uninterrupted CPU execution.
    void checkSplitFloor()
    {
        std::cout << "Split floor, 1000 particles, sort and continuation" << '\n';
        Column cpu("split-cpu", DEMExecutionMode::Cpu, Scene::SplitFloor, KernelCorrection::None);
        Column gpu("split-gpu", DEMExecutionMode::Gpu, Scene::SplitFloor, KernelCorrection::None);
        cpu.configure();
        cpu.addSteps(k_sortInterval + k_continuationSteps);
        cpu.run();
        cpu.checkDownload(DEMExecutionMode::Cpu);

        gpu.configure();
        gpu.addSteps(k_sortInterval);
        gpu.run();
        gpu.checkDownload(DEMExecutionMode::Gpu);
        require(gpu.stepIndex() == k_sortInterval && gpu.result().positionCommitTime_ == gpu.time(),
                "The split must coincide with the 100th advection update.");
        gpu.addSteps(k_continuationSteps);
        gpu.run();
        gpu.checkDownload(DEMExecutionMode::Gpu, 2);
        require(gpu.stepIndex() == k_sortInterval + k_continuationSteps && gpu.time() == cpu.time() &&
                    gpu.result().acceptedTime_ == gpu.time() && gpu.result().positionCommitTime_ == gpu.time(),
                "Continuing after the sort lost the DEM or SPH clock.");
        compare(cpu.result(), gpu.result(), 0, 1000);
    }

    /// The last row limits the first exchange to 10 DEM steps and closes the advection window there.
    /// With h = 0.065 m the acoustic and advection limits are 1.026 ms and 0.903 ms, respectively.
    void checkTimeStepReduction(Scene scene, std::size_t particleCount)
    {
        Column cpu("tail-cpu", DEMExecutionMode::Cpu, scene, KernelCorrection::None);
        Column gpu("tail-gpu", DEMExecutionMode::Gpu, scene, KernelCorrection::None);
        for (auto* solver : {&cpu, &gpu})
        {
            solver->configure();
            solver->addSteps(10);
            solver->initialize();
            for (int step = 0; step < 9; ++step)
            {
                solver->step();
            }
            require(solver->result().acceptedTime_ == 0, "The first exchange arrived before its acoustic limit.");
            solver->step();
            require(solver->result().acceptedTime_ == solver->time() &&
                        solver->result().positionCommitTime_ == solver->time(),
                    "The last particle did not limit both time scales.");
            solver->finalize();
        }
        compare(cpu.result(), gpu.result(), 0, particleCount);
    }

    /// With short DEM steps the first exchange occurs on step 19 and its load is held through step 20.
    SPHCouplingResult runShortSteps(const fs::path& output, DEMExecutionMode mode)
    {
        Column solver(output, mode, Scene::FixedWall, KernelCorrection::None);
        solver.configure();
        solver.setTimeStep(0.0001);
        solver.addSteps(20);
        solver.initialize();
        for (int i = 0; i < 18; ++i)
        {
            solver.step();
        }
        require(solver.result().acceptedTime_ == 0 && solver.result().wallLoads_.empty(),
                "The solver published an incomplete acoustic step.");
        solver.step();
        const Real exchangeTime = solver.time();
        solver.step();
        solver.finalize();
        solver.checkDownload(mode);
        require(solver.result().acceptedTime_ == exchangeTime && solver.result().positionCommitTime_ == 0 &&
                    solver.result().wallLoads_.front().force_.y < 0,
                "The solver failed to hold the initial downward reaction at the first acoustic endpoint.");
        return solver.result();
    }
} // namespace

/// Compare CPU and GPU execution, including GPU continuation from coupled checkpoints.
int main()
{
    try
    {
        const fundem::test::TemporaryWorkingDirectory workingDirectory;
        checkRun("fluid", Scene::Fluid, KernelCorrection::None);
        checkRun("fluid-linear", Scene::Fluid, KernelCorrection::Linear);
        checkRun("wall", Scene::FixedWall, KernelCorrection::None);
        checkRun("wall-linear", Scene::FixedWall, KernelCorrection::Linear);
        std::cout << "Held wall reaction\n";
        const auto cpu = runShortSteps("short-cpu", DEMExecutionMode::Cpu);
        const auto gpu = runShortSteps("short-gpu", DEMExecutionMode::Gpu);
        compare(cpu, gpu);
        checkTimeStepReduction(Scene::FastTailParticle, 641);
        checkTimeStepReduction(Scene::FastTailMultipleGroups, 2049);
        checkSplitFloor();
        checkMotion("free-plate", Scene::FreePlate);
        checkMotion("prescribed-plate", Scene::PrescribedPlate);
        checkMotion("two-free-plates", Scene::TwoFreePlates);
        checkMotion("fixed-and-free", Scene::FixedAndFreePlates);
        checkMotion("loaded-plate", Scene::LoadedPlate);
#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        checkMovingContinuation("loaded-gpu-cpu", DEMExecutionMode::Gpu, DEMExecutionMode::Cpu);
        checkMovingContinuation("loaded-cpu-gpu", DEMExecutionMode::Cpu, DEMExecutionMode::Gpu);
        checkMovingContinuation("loaded-gpu-gpu", DEMExecutionMode::Gpu, DEMExecutionMode::Gpu);
#endif
        checkRun("surface-tension", Scene::SurfaceTension, KernelCorrection::Linear);
        checkJets("delayed-jet", Scene::DelayedJet);
        checkJets("capillary-jets", Scene::CapillaryJets);
        checkJetPlate();
        checkSeparateDrops();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
