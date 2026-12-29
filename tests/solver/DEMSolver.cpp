/// @file DEMSolver.cpp
#include "solver/DEMSolver.h"

#if FUNDEMGAMMA_HAS_CUDA
#include "data/CudaStatus.h"
#endif

#include "geometry/types/GeometryInput.h"
#include "geometry/types/myLevelsetGeometry.h"

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
#include "OutputChecks.h"
#include "data/Hdf5IO.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    using namespace fundem;
    namespace fs = std::filesystem;

    constexpr Real k_timeStep = 0.001;
    constexpr Real k_sphereRadius = 0.5;
    constexpr Real k_normalStiffness = 1000;
    constexpr Real k_torsionalStiffness = 4;
    struct CouplingLoads
    {
        Vec3 externalForce_;
        Vec3 externalTorque_;
        Vec3 couplingForce_;
        Vec3 couplingTorque_;
    };

    constexpr CouplingLoads k_levelSetLoads{{1000, 0, 0}, {0, 0, 4000}, {3000, 0, 0}, {0, 0, 8000}};
    constexpr CouplingLoads k_sphereLoads{{-1000, 0, 0}, {0, 0, -2000}, {-2000, 0, 0}, {0, 0, -3000}};

    /// Selects the prescribed motion fixture.
    enum class PrescribedMotion
    {
        None, SeparateSpheres, RotateContactNormal
    };

    /// Stops the test at the first unsatisfied expectation.
    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    /// Provides isolated output paths for tests running concurrently.
    class TemporaryDirectory
    {
    public:
        TemporaryDirectory()
            : path_(fs::temp_directory_path() /
                  ("fundemgamma-dem-solver-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
        {
            require(fs::create_directory(path_), "Could not create the DEMSolver test directory.");
        }

        ~TemporaryDirectory()
        {
            std::error_code error;
            fs::remove_all(path_, error);
        }

        const fs::path path_;
    };

    /// Builds a small contact model through the normal DEMSolver configuration interface.
    class DEMSolverProbe final : public DEMSolver
    {
    public:
        DEMSolverProbe(fs::path outputDirectory, DEMExecutionMode mode = DEMExecutionMode::Cpu)
            : outputDirectory_(std::move(outputDirectory)), mode_(mode)
        {
        }

        using DEMSolver::add;
        using DEMSolver::addSteps;
        using DEMSolver::geometries;
        using DEMSolver::levelSetParticles;
        using DEMSolver::particleMaterials;
        using DEMSolver::setAnimationOutputFields;
        using DEMSolver::setAnimationOutputIntervalSteps;
        using DEMSolver::setTimeStep;
        using DEMSolver::spheres;
        using DEMSolver::step;
        using DEMSolver::stepIndex;
        using DEMSolver::time;
        using DEMSolver::writeAnimationFrame;

        /// Selects the fixture backend and output directory for a fresh or restored case.
        void configureExecution()
        {
            switch (mode_)
            {
            case DEMExecutionMode::Cpu:
                setExecutionCpu(1);
                break;
            case DEMExecutionMode::Gpu:
                setExecutionGpu(0);
                break;
            case DEMExecutionMode::Hybrid:
                setExecutionHybrid(1, 0);
                break;
            }
            setOutputDirectory(outputDirectory_.string());
        }

        /// Creates one sphere and a prescribed law that produces a known force at any overlap.
        void configure() override
        {
            configureExecution();
            setDomain({-8, -8, -8}, {8, 8, 8});
            setGravity({0, 0, 0});
            setTimeStep(k_timeStep);

            ParticleMaterial material;
            material.setDensity(1000);
            material.setYoungModulus(20000);
            material.setPoissonRatio(0.25);
            add(material);

            LinearContactMaterial contactMaterial;
            contactMaterial.setParticleMaterialIndices(particleMaterials(), 0, 0);
            contactMaterial.setNormalStiffness(k_normalStiffness);
            contactMaterial.setTorsionalStiffness(k_torsionalStiffness);
            contactMaterial.setTorsionalFrictionCoefficient(10);
            contactMaterial.setStiffnessEnabled(true);
            add(contactMaterial);
            addSphere(-0.25);
        }

        /// Adds a sphere with the same material and a common velocity in the y direction.
        void addSphere(Real x)
        {
            Sphere sphere;
            sphere.setRadiusAndParticleMaterialIndex(particleMaterials(), k_sphereRadius, 0);
            sphere.setPosition({x, 0, 0});
            sphere.setVelocity({0, 1, 0});
            add(sphere);
        }

        /// Adds an isolated moving level-set particle with unequal principal inertias.
        void addMovingLevelSet(const Vec3& angularVelocity = {})
        {
            GeometryInput geometry;
            geometry.setGrid({-0.5, -0.5, -0.5}, {2, 2, 2}, 1);
            geometry.setVolume(1);
            geometry.setUnitDensityInertiaTensor(Mat3::diagonal({2, 3, 4}));
            geometry.setSignedDistances(std::vector<Real>(8));
            std::vector<SurfaceNode> nodes(3);
            nodes[0].setLocalPosition({-0.5, -0.5, 0});
            nodes[1].setLocalPosition({0.5, -0.5, 0});
            nodes[2].setLocalPosition({0, 0.5, 0});
            for (auto& node : nodes)
            {
                node.setArea(0.2);
            }
            geometry.setSurfaceNodes(nodes);
            SurfaceTriangle triangle;
            triangle.setNodeIndices({0, 1, 2});
            geometry.setSurfaceTriangles({triangle});

            LevelSetParticle particle;
            particle.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), add(geometry), 0);
            particle.setPosition({0, 3, 0});
            particle.setVelocity({0, 2, 0});
            particle.setAngularVelocity(angularVelocity);
            add(particle);
        }

        /// Creates exactly one contact of each type with nonzero tangential or rotational history.
        void configureContactArchive()
        {
            configure();

            LinearContactMaterial sphereLaw;
            sphereLaw.setParticleMaterialIndices(particleMaterials(), 0, 0);
            sphereLaw.setNormalStiffness(k_normalStiffness);
            sphereLaw.setSlidingStiffness(12);
            sphereLaw.setRollingStiffness(8);
            sphereLaw.setTorsionalStiffness(k_torsionalStiffness);
            sphereLaw.setSlidingFrictionCoefficient(10);
            sphereLaw.setRollingFrictionCoefficient(10);
            sphereLaw.setTorsionalFrictionCoefficient(10);
            sphereLaw.setStiffnessEnabled(true);
            add(sphereLaw);

            const auto addSpinningSphere = [&](Real x, const Vec3& velocity)
            {
                Sphere sphere;
                sphere.setRadiusAndParticleMaterialIndex(particleMaterials(), k_sphereRadius, 0);
                sphere.setPosition({x, 0, 0});
                sphere.setVelocity(velocity);
                sphere.setAngularVelocity({1, 0, 1});
                add(sphere);
            };
            addSpinningSphere(0.25, {});
            addSpinningSphere(3.9, {0, 1, 0});

            LevelSetContactMaterial levelSetLaw;
            levelSetLaw.setParticleMaterialIndices(particleMaterials(), 0, 0);
            levelSetLaw.setNormalStiffnessPerUnitArea(1000);
            levelSetLaw.setTangentialStiffnessPerUnitArea(20);
            levelSetLaw.setTangentialFrictionCoefficient(10);
            add(levelSetLaw);

            levelset::BoxParticle box(Vec3{1, 1, 1});
            box.buildLevelsetGrid(0.25, 4);
            GeometryInput geometry = box;
            SurfaceNode contactNode;
            contactNode.setLocalPosition({0.5, 0, 0});
            contactNode.setArea(1);
            geometry.setSurfaceNodes({contactNode});
            geometry.setSurfaceTriangles({});
            const int geometryIndex = add(geometry);

            const auto addBox = [&](const Vec3& position, bool fixed)
            {
                LevelSetParticle particle;
                particle.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex, 0);
                particle.setPosition(position);
                if (fixed)
                {
                    particle.setInfiniteMass();
                }
                else
                {
                    particle.setVelocity({0, 1, 0});
                }
                add(particle);
            };
            addBox({3, 0, 0}, true);
            addBox({-0.25, 3, 0}, false);
            addBox({0.65, 3, 0}, true);
        }

        std::vector<std::size_t> evaluatedSteps_;
        std::vector<std::size_t> levelSetCoupledSteps_;
        std::vector<std::size_t> sphereCoupledSteps_;
        bool probeCouplingLoads_{false};
        fs::path frameBlocker_;
        std::size_t failingStep_{std::numeric_limits<std::size_t>::max()};
        PrescribedMotion prescribedMotion_{PrescribedMotion::None};
        int initialSphereContacts_{-1};

    private:
        /// Applies the selected sphere motion before the CPU contact search.
        void applyPrescribedMotionCpu(
            const DEMParticleMotionHost<Sphere>& spheres, const DEMParticleMotionHost<LevelSetParticle>&,
            std::size_t evaluationStep) override
        {
            // Hybrid dispatches sphere motion to the device hook.
            if (spheres.size_ == 0)
            {
                return;
            }
            if (prescribedMotion_ == PrescribedMotion::SeparateSpheres && evaluationStep == 0)
            {
                spheres[1].position_ = separatedPosition_;
            }
            if (prescribedMotion_ == PrescribedMotion::RotateContactNormal)
            {
                if (evaluationStep == 0)
                {
                    spheres[0].velocity_ = spheres[1].velocity_ = Vec3::zero();
                    spheres[0].angularVelocity_ = initialSpin_;
                }
                else if (evaluationStep == 2)
                {
                    spheres[1].position_ = rotatedPosition_;
                    spheres[0].angularVelocity_ = Vec3::zero();
                }
            }
        }

#if FUNDEMGAMMA_HAS_CUDA
        /// Enqueues the same prescribed edits before the GPU contact search.
        void applyPrescribedMotionGpu(
            const DEMParticleMotionDevice<SphereStorage>& spheres, const DEMParticleMotionDevice<LevelSetParticleStorage>&,
            const std::size_t*, cudaStream_t stream) override
        {
            // These host pose edits are fixtures for initialization and explicit step() calls only.
            cudaStreamCaptureStatus captureStatus;
            throwOnCudaError(cudaStreamIsCapturing(stream, &captureStatus));
            if (captureStatus == cudaStreamCaptureStatusActive)
            {
                return;
            }
            const auto evaluationStep = stepIndex();
            auto* positions = spheres.fieldData<PointMass::PositionField>();
            auto* angularVelocities = spheres.fieldData<RigidBody::AngularVelocityField>();
            if (prescribedMotion_ == PrescribedMotion::SeparateSpheres && evaluationStep == 0)
            {
                throwOnCudaError(cudaMemcpyAsync(positions + 1, &separatedPosition_, sizeof(Vec3),
                                                 cudaMemcpyHostToDevice, stream));
            }
            if (prescribedMotion_ == PrescribedMotion::RotateContactNormal)
            {
                if (evaluationStep == 0)
                {
                    throwOnCudaError(cudaMemsetAsync(
                        spheres.fieldData<PointMass::VelocityField>(), 0, spheres.size_ * sizeof(Vec3), stream));
                    throwOnCudaError(cudaMemcpyAsync(angularVelocities, &initialSpin_, sizeof(Vec3),
                                                     cudaMemcpyHostToDevice, stream));
                }
                else if (evaluationStep == 2)
                {
                    throwOnCudaError(cudaMemcpyAsync(positions + 1, &rotatedPosition_, sizeof(Vec3),
                                                     cudaMemcpyHostToDevice, stream));
                    throwOnCudaError(cudaMemsetAsync(angularVelocities, 0, sizeof(Vec3), stream));
                }
            }
        }
#endif

        /// Observes CPU contacts and supplies the external part of the coupling fixture's loads.
        void applyExternalLoadsCpu(
            const DEMParticleStatesHost<Sphere>& spheres, const DEMParticleStatesHost<LevelSetParticle>& levelSets,
            const SphereRelatedInteractionStorage& sphereInteractions, const SphereRelatedInteractionStorage&,
            const LevelSetInteractionStorage&, std::size_t evaluationStep) override
        {
            if (evaluationStep == 0)
            {
                initialSphereContacts_ = sphereInteractions.contactCount();
            }
            if (prescribedMotion_ == PrescribedMotion::RotateContactNormal)
            {
                for (std::size_t row = 0; row < spheres.size_; ++row)
                {
                    spheres[row].force_ = spheres[row].torque_ = Vec3::zero();
                }
            }
            setExternalCouplingLoadsHost(spheres, k_sphereLoads, evaluationStep);
            setExternalCouplingLoadsHost(levelSets, k_levelSetLoads, evaluationStep);
            recordLoadEvaluation(evaluationStep);
        }

        /// Checks host-side coupling order and adds the test reaction in CPU and Hybrid modes.
        void applyCouplingCpu(
            const DEMParticleStatesHost<Sphere>& spheres,
            const DEMParticleStatesHost<LevelSetParticle>& levelSets) override
        {
            if (probeCouplingLoads_)
            {
                const bool hasHostSpheres = mode_ == DEMExecutionMode::Cpu;
                require(mode_ != DEMExecutionMode::Gpu && levelSets.size_ == 1 &&
                            spheres.size_ == (hasHostSpheres ? 1 : 0),
                        "The host coupling hook received the wrong backend or particle rows.");
                const auto row = levelSets[0];
                addProbedCouplingLoads(row.force_, row.torque_, levelSetCoupledSteps_, k_levelSetLoads);
                if (hasHostSpheres)
                {
                    const auto sphere = spheres[0];
                    addProbedCouplingLoads(sphere.force_, sphere.torque_, sphereCoupledSteps_, k_sphereLoads);
                }
            }
        }

#if FUNDEMGAMMA_HAS_CUDA
        /// Observes GPU load evaluations after the contact and bond launches.
        void applyExternalLoadsGpu(
            const DEMParticleStatesDevice<SphereStorage>& spheres,
            const DEMParticleStatesDevice<LevelSetParticleStorage>& levelSets,
            const SphereRelatedInteractionStorage&, const SphereRelatedInteractionStorage&,
            const LevelSetInteractionStorage&, const std::size_t*, cudaStream_t stream) override
        {
            if (prescribedMotion_ == PrescribedMotion::RotateContactNormal)
            {
                throwOnCudaError(cudaMemsetAsync(
                    spheres.fieldData<PointMass::ForceField>(), 0, spheres.size_ * sizeof(Vec3), stream));
                throwOnCudaError(cudaMemsetAsync(
                    spheres.fieldData<RigidBody::TorqueField>(), 0, spheres.size_ * sizeof(Vec3), stream));
            }
            // Graph capture records kernels once. Only live host evaluations can be sampled here.
            cudaStreamCaptureStatus captureStatus;
            throwOnCudaError(cudaStreamIsCapturing(stream, &captureStatus));
            if (captureStatus == cudaStreamCaptureStatusNone)
            {
                setExternalCouplingLoadsDevice(spheres, k_sphereLoads, stepIndex(), stream);
                setExternalCouplingLoadsDevice(levelSets, k_levelSetLoads, stepIndex(), stream);
                recordLoadEvaluation(stepIndex());
            }
        }

        /// Observes one load evaluation per step and applies sphere loads on the device stream.
        void applyExternalLoadsHybrid(
            const DEMParticleStatesDevice<SphereStorage>& spheres, const DEMParticleStatesHost<LevelSetParticle>& levelSets,
            const SphereRelatedInteractionStorage&, const SphereRelatedInteractionStorage&,
            const LevelSetInteractionStorage::ConstHostView&, std::size_t evaluationStep, cudaStream_t stream) override
        {
            if (prescribedMotion_ == PrescribedMotion::RotateContactNormal)
            {
                throwOnCudaError(cudaMemsetAsync(
                    spheres.fieldData<PointMass::ForceField>(), 0, spheres.size_ * sizeof(Vec3), stream));
                throwOnCudaError(cudaMemsetAsync(
                    spheres.fieldData<RigidBody::TorqueField>(), 0, spheres.size_ * sizeof(Vec3), stream));
            }
            setExternalCouplingLoadsDevice(spheres, k_sphereLoads, evaluationStep, stream);
            setExternalCouplingLoadsHost(levelSets, k_levelSetLoads, evaluationStep);
            recordLoadEvaluation(evaluationStep);
        }

        /// Checks device loads after the external hook and writes the combined loads on the same stream.
        void applyCouplingGpu(
            const DEMParticleStatesDevice<SphereStorage>& spheres,
            const DEMParticleStatesDevice<LevelSetParticleStorage>& levelSets,
            cudaStream_t stream) override
        {
            if (probeCouplingLoads_)
            {
                const bool hasDeviceLevelSets = mode_ == DEMExecutionMode::Gpu;
                require(mode_ != DEMExecutionMode::Cpu && spheres.size_ == 1 &&
                            levelSets.size_ == (hasDeviceLevelSets ? 1 : 0),
                        "The device coupling hook received the wrong backend or particle rows.");
                if (hasDeviceLevelSets)
                {
                    addProbedCouplingLoadsDevice(levelSetCoupledSteps_, levelSets, k_levelSetLoads, stream);
                }
                addProbedCouplingLoadsDevice(sphereCoupledSteps_, spheres, k_sphereLoads, stream);
            }
        }

        /// Seeds the external force and torque for one device fixture row.
        template <class t_storage>
        void setExternalCouplingLoadsDevice(const DEMParticleStatesDevice<t_storage>& particles,
                                            const CouplingLoads& loads, std::size_t evaluationStep, cudaStream_t stream)
        {
            if (probeCouplingLoads_)
            {
                require(particles.size_ == 1, "The external load hook did not receive its device fixture row.");
                const Real scale = 1 + static_cast<Real>(evaluationStep);
                writeCouplingLoadsDevice(
                    particles, scale * loads.externalForce_, scale * loads.externalTorque_, stream);
            }
        }

        /// Reads the assembled device loads before adding the coupling loads on the callback stream.
        template <class t_storage>
        void addProbedCouplingLoadsDevice(
            std::vector<std::size_t>& coupledSteps,
            const DEMParticleStatesDevice<t_storage>& particles,
            const CouplingLoads& loads,
            cudaStream_t stream)
        {
            Vec3 force;
            Vec3 torque;
            throwOnCudaError(cudaMemcpyAsync(&force, particles.template fieldData<PointMass::ForceField>(),
                                             sizeof(Vec3), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaMemcpyAsync(&torque, particles.template fieldData<RigidBody::TorqueField>(),
                                             sizeof(Vec3), cudaMemcpyDeviceToHost, stream));
            throwOnCudaError(cudaStreamSynchronize(stream));
            addProbedCouplingLoads(force, torque, coupledSteps, loads);
            writeCouplingLoadsDevice(particles, force, torque, stream);
        }

        /// Copies the fixture loads to the device and keeps the source values alive until completion.
        template <class t_storage>
        static void writeCouplingLoadsDevice(const DEMParticleStatesDevice<t_storage>& particles,
                                             const Vec3& force, const Vec3& torque, cudaStream_t stream)
        {
            throwOnCudaError(cudaMemcpyAsync(particles.template fieldData<PointMass::ForceField>(), &force,
                                             sizeof(Vec3), cudaMemcpyHostToDevice, stream));
            throwOnCudaError(cudaMemcpyAsync(particles.template fieldData<RigidBody::TorqueField>(), &torque,
                                             sizeof(Vec3), cudaMemcpyHostToDevice, stream));
            throwOnCudaError(cudaStreamSynchronize(stream));
        }
#endif

        /// Seeds the external force and torque for one host fixture row.
        template <class t_particle>
        void setExternalCouplingLoadsHost(const DEMParticleStatesHost<t_particle>& particles,
                                          const CouplingLoads& loads, std::size_t evaluationStep)
        {
            if (probeCouplingLoads_)
            {
                require(particles.size_ == 1, "The external load hook did not receive its host fixture row.");
                const Real scale = 1 + static_cast<Real>(evaluationStep);
                const auto row = particles[0];
                row.force_ = scale * loads.externalForce_;
                row.torque_ = scale * loads.externalTorque_;
            }
        }

        /// Requires the corresponding external load evaluation before adding the fixture's reaction.
        void addProbedCouplingLoads(
            Vec3& force,
            Vec3& torque,
            std::vector<std::size_t>& coupledSteps,
            const CouplingLoads& loads)
        {
            const std::size_t evaluationStep = stepIndex();
            require(evaluatedSteps_.size() == coupledSteps.size() + 1 && evaluatedSteps_.back() == evaluationStep,
                    "The coupling hook must follow exactly one external load evaluation at the same step.");
            const Real scale = 1 + static_cast<Real>(evaluationStep);
            require(force == scale * loads.externalForce_ && torque == scale * loads.externalTorque_,
                    "The coupling hook must see the external force and torque for the current step.");
            force += scale * loads.couplingForce_;
            torque += scale * loads.couplingTorque_;
            coupledSteps.push_back(evaluationStep);
        }

        /// Records a force dispatch and applies the requested failure fixture.
        void recordLoadEvaluation(std::size_t step)
        {
            evaluatedSteps_.push_back(step);
            if (step == 0 && !frameBlocker_.empty())
            {
                fs::create_directories(frameBlocker_.parent_path());
                std::ofstream(frameBlocker_) << "Intentional frame collision.";
                require(fs::is_regular_file(frameBlocker_), "Could not block the selected animation frame.");
                frameBlocker_.clear();
            }
            if (step == failingStep_)
            {
                throw std::runtime_error("Intentional load calculation error.");
            }
        }

        fs::path outputDirectory_;
        DEMExecutionMode mode_;
        const Vec3 separatedPosition_{3, 0, 0};
        const Vec3 rotatedPosition_{-0.25, 0.5, 0};
        const Vec3 initialSpin_{-1, 0, 0};
    };

    /// No-work runs leave the clock, configuration, and output directory untouched.
    void checkEmptyRun(const fs::path& root, DEMExecutionMode mode)
    {
        DEMSolverProbe solver(root, mode);
        solver.configure();
        solver.addSteps(0);
        solver.run();
        require(solver.state() == DEMSolverState::Configurating && solver.stepIndex() == 0 && solver.time() == 0,
                "A run without steps changed the DEMSolver state or clock.");
        require(solver.evaluatedSteps_.empty() && !fs::exists(root), "A run without steps did work.");
        solver.setAnimationOutputIntervalSteps(3);
    }

    /// Checks strict radius clearance using a face node and a smaller interior distance.
    void checkSdfGridBoundaryClearance(const fs::path& root)
    {
        for (const Real boundaryDistance : {-k_sphereRadius, Real{0}, 0.5 * k_sphereRadius,
                                           k_sphereRadius, 2 * k_sphereRadius})
        {
            const auto output = root / std::to_string(boundaryDistance);
            DEMSolverProbe solver(output);
            solver.configure();

            GeometryInput geometry;
            geometry.setGrid({-1, -1, -1}, {3, 3, 3}, 1);
            std::vector<Real> distances(27);
            distances[4] = boundaryDistance;
            distances[13] = 0.25 * k_sphereRadius;
            geometry.setSignedDistances(std::move(distances));
            solver.add(geometry);

            bool rejected = false;
            try
            {
                solver.initialize();
                solver.finalize();
            }
            catch (const std::invalid_argument& error)
            {
                rejected = std::string_view(error.what()).find("positive grid boundary signed distance") !=
                           std::string_view::npos;
                require(rejected, "Unexpected error in the level-set grid boundary test.");
            }
            const bool expectRejection = boundaryDistance > 0 && boundaryDistance <= k_sphereRadius;
            require(rejected == expectRejection, "The positive boundary distance must strictly exceed the sphere radius.");
            if (expectRejection)
            {
                require(solver.state() == DEMSolverState::Configurating && !fs::exists(output),
                        "An invalid boundary distance must fail before initializing output.");
                solver.setAnimationOutputIntervalSteps(3);
            }
        }
    }

    /// Checks that small geometric overlaps reach the normal springs on both level-set contact paths.
    void checkLevelSetOverlapForces(const fs::path& root, DEMExecutionMode mode)
    {
        levelset::BoxWall wall({1.5, 2, 2});
        wall.buildLevelsetGrid(0.5, 3);
        for (int direction : {-1, 0, 1})
        {
            DEMSolverProbe solver(root / std::to_string(direction), mode);
            solver.configure();
            solver.addMovingLevelSet();

            LevelSetContactMaterial nodeLaw;
            nodeLaw.setParticleMaterialIndices(solver.particleMaterials(), 0, 0);
            nodeLaw.setNormalStiffnessPerUnitArea(1000);
            solver.add(nodeLaw);

            // Each wall moves one representable step either side of tangency. Its face lies between SDF samples.
            const Real displacement = direction * 0x1p-52;
            const int wallIndex = solver.add(wall);
            LevelSetParticle boundary;
            boundary.setGeometryAndParticleMaterialIndices(solver.geometries(), solver.particleMaterials(), wallIndex, 0);
            boundary.setInfiniteMass();
            boundary.setPosition({-1.5 + displacement, 0, 0});
            solver.add(boundary);
            boundary.setPosition({-1.25 + displacement, 3, 0});
            solver.add(boundary);

            solver.initialize();
            solver.finalize();
            const Real penetration = displacement > 0 ? displacement : 0;
            require(solver.spheres().host(0).force().x == k_normalStiffness * penetration,
                    "Sphere contact force does not match the geometric overlap.");
            // Only the leftmost node reaches the second wall. Its tributary area is 0.2.
            require(solver.levelSetParticles().host(0).force().x == 1000 * 0.2 * penetration,
                    "Level-set node force does not match the geometric overlap.");
        }
    }

    /// A newly added contact contributes to the first half kick of a continuation.
    void checkNewModelForces(const fs::path& root, DEMExecutionMode mode)
    {
        DEMSolverProbe solver(root, mode);
        solver.configure();
        solver.addSteps(1);
        solver.initialize();
        solver.step();
        solver.finalize();
        const Real firstPosition = solver.spheres().host(0).position().x;
        const Real inverseMass = solver.spheres().host(0).inverseMass();
        const Real xSeparation = 0.5;
        // The first sphere has already drifted one time step in y when the second sphere is added.
        const Real contactDistance = std::hypot(xSeparation, k_timeStep);
        const Real overlap = 2 * k_sphereRadius - contactDistance;
        const Real normalX = -xSeparation / contactDistance;
        const Real expectedVelocity = 0.5 * k_timeStep * k_normalStiffness * overlap * inverseMass * normalX;
        solver.addSphere(0.25);
        solver.addSteps(1);
        solver.initialize();
        solver.step();
        solver.finalize();
        require(solver.stepIndex() == 2 && solver.state() == DEMSolverState::Configurating,
                "The modified model did not advance one step.");
        require(solver.evaluatedSteps_ == std::vector<std::size_t>{0, 1, 1, 2},
                "The continuation did not evaluate loads at its starting step.");
        const auto& sphere = solver.spheres().host(0);
        require(isNearlyEqual(sphere.position().x, firstPosition + expectedVelocity * k_timeStep, 1.e-12, 0),
                "The new contact did not contribute to the first half kick.");
    }

    /// Checks that the native integrator applied the initialized and endpoint loads.
    void checkIntegratedCouplingLoads(const RigidBody& particle, const Vec3& initialPosition,
                                     const Vec3& initialVelocity, const CouplingLoads& loads)
    {
        const Real halfTimeStep = 0.5 * k_timeStep;
        const Vec3 initialForce = loads.externalForce_ + loads.couplingForce_;
        const Vec3 initialTorque = loads.externalTorque_ + loads.couplingTorque_;
        const Vec3 finalForce = 2 * initialForce;
        const Vec3 finalTorque = 2 * initialTorque;
        const Vec3 driftVelocity = initialVelocity + halfTimeStep * particle.inverseMass() * initialForce;
        const Vec3 expectedPosition = initialPosition + k_timeStep * driftVelocity;
        const Vec3 expectedVelocity = driftVelocity + halfTimeStep * particle.inverseMass() * finalForce;
        // Both torques act along the same principal axis throughout the drift.
        const Vec3 expectedAngularVelocity =
            particle.inverseInertiaTensor() * (halfTimeStep * (initialTorque + finalTorque));
        require(particle.force() == finalForce && particle.torque() == finalTorque,
                "The completed step did not retain the combined endpoint loads.");
        require(distance(particle.position(), expectedPosition) < 1.e-12,
                "The first half-kick omitted the initialized coupling force.");
        require(distance(particle.velocity(), expectedVelocity) < 1.e-12,
                "The final half-kick omitted the endpoint coupling force.");
        require(distance(particle.angularVelocity(), expectedAngularVelocity) < 1.e-12,
                "One of the half-kicks omitted the coupling torque.");
    }

    /// Exercises initialization and both half-kicks for one sphere and one level-set particle.
    void checkCouplingLoads(const fs::path& root, DEMExecutionMode mode)
    {
        DEMSolverProbe solver(root, mode);
        solver.configure();
        solver.addMovingLevelSet();
        solver.probeCouplingLoads_ = true;
        solver.addSteps(1);
        solver.initialize();

        const std::vector<std::size_t> initialEvaluations{0};
        require(solver.evaluatedSteps_ == initialEvaluations &&
                solver.levelSetCoupledSteps_ == initialEvaluations && solver.sphereCoupledSteps_ == initialEvaluations,
                "Initialization did not evaluate the external and coupling loads at step zero.");

        solver.step();
        solver.finalize();
        const std::vector<std::size_t> completedEvaluations{0, 1};
        require(solver.evaluatedSteps_ == completedEvaluations &&
                solver.levelSetCoupledSteps_ == completedEvaluations &&
                solver.sphereCoupledSteps_ == completedEvaluations,
                "The completed step must evaluate external loads and both coupling hooks once.");
        checkIntegratedCouplingLoads(solver.spheres().host(0), {-0.25, 0, 0}, {0, 1, 0}, k_sphereLoads);
        checkIntegratedCouplingLoads(solver.levelSetParticles().host(0), {0, 3, 0}, {0, 2, 0}, k_levelSetLoads);
    }

    /// A freely rotating asymmetric level-set particle conserves angular momentum.
    void checkTorqueFreeRotation(const fs::path& root, DEMExecutionMode mode)
    {
        Quaternion orientations[3];
        const Vec3 initialSpin{1, 2, 3};
        const std::size_t stepCounts[]{8, 16, 32};
        for (std::size_t run = 0; run < 3; ++run)
        {
            DEMSolverProbe solver(root / std::to_string(run), mode);
            solver.configure();
            solver.addMovingLevelSet(initialSpin);
            solver.setTimeStep(1.0 / static_cast<Real>(stepCounts[run]));
            solver.addSteps(stepCounts[run]);
            solver.run();

            const auto& particle = solver.levelSetParticles().host(0);
            const auto& orientation = particle.orientation();
            const auto& inertia = particle.inertiaTensor();
            const Vec3 worldMomentum = rotateUnit(
                orientation, inertia * inverseRotateUnit(orientation, particle.angularVelocity()));
            require(distance(worldMomentum, inertia * initialSpin) < 1.e-8,
                    "Torque-free motion changed world angular momentum.");
            require(distance(particle.angularVelocity(), initialSpin) > 0.1,
                    "Torque-free asymmetric motion kept world angular velocity constant.");
            orientations[run] = orientation;
        }
        const Real coarseError = norm(orientations[0] - orientations[1]);
        const Real fineError = norm(orientations[1] - orientations[2]);
        require(fineError > 0 && coarseError > 3 * fineError,
                "Torque-free orientation did not converge at second order.");
    }

    /// Prescribed motion must affect the first contact search at step zero.
    void checkPrescribedMotion(const fs::path& root, DEMExecutionMode mode)
    {
        DEMSolverProbe solver(root, mode);
        solver.configure();
        solver.addSphere(0.25);
        solver.prescribedMotion_ = PrescribedMotion::SeparateSpheres;
        solver.addSteps(1);
        solver.run();
        require(isNearlyEqual(solver.spheres().host(1).position().x, 3),
                "The prescribed step-zero sphere position was not applied.");
        if (mode == DEMExecutionMode::Cpu)
        {
            require(solver.initialSphereContacts_ == 0, "The initial loads saw contacts from the unmodified pose.");
        }
    }

    /// The DEMSolver must validate a bond against its own fracture material.
    void checkBondMaterial(const fs::path& root, DEMExecutionMode mode)
    {
        DEMSolverProbe solver(root, mode);
        solver.configure();
        solver.addSphere(0.25);

        BondMaterial elastic;
        elastic.setYoungModulus(20000);
        elastic.setPoissonRatio(0.25);
        BondMaterial fracture = elastic;
        fracture.setCohesion(100);
        fracture.setTensileStrength(100);
        fracture.setFractureEnabled(true);
        const auto row = solver.add(fracture);
        Bond bond;
        bond.setParticlePair(solver.spheres(), {}, -Vec3::unitX(), 0, 1);
        bond.setBondMaterialIndexAndCrossSectionArea(elastic, static_cast<int>(row), 0);

        bool rejected = false;
        try
        {
            solver.add(bond);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        require(rejected, "A zero-area bond was accepted against the DEMSolver fracture material.");
        bond.setBondMaterialIndexAndCrossSectionArea(fracture, static_cast<int>(row), 0.1);
        require(solver.add(bond) == 0, "Rejection inserted a bond or a valid replacement was rejected.");

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
        // Equal row numbers are valid for a mixed pair. Elastic bonds may have zero area.
        solver.addMovingLevelSet();
        Bond mixed;
        mixed.setParticlePair(solver.spheres(), solver.levelSetParticles(), {}, -Vec3::unitY(), 0, 0);
        mixed.setBondMaterialIndexAndCrossSectionArea(elastic, static_cast<int>(solver.add(elastic)), 0);
        solver.add(mixed);
        solver.setAnimationOutputIntervalSteps(1);
        solver.addSteps(2);
        solver.run();
        const auto archive = root / "checkpoint/restart.fstart";
        DEMSolverProbe restored(root / "restored", mode);
        restored.configureExecution();
        const auto invalidArchive = root / "invalid.fstart";
        const auto rejectInvalidBond = [&](const char* column, hid_t type, const void* value)
        {
            fs::copy_file(archive, invalidArchive, fs::copy_options::overwrite_existing);
            {
                const outputDetail::File file{H5Fopen(invalidArchive.string().c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
                const outputDetail::Dataset field{H5Dopen2(file.id(), column, H5P_DEFAULT)};
                require(H5Dwrite(field.id(), type, H5S_ALL, H5S_ALL, H5P_DEFAULT, value) >= 0,
                        "Could not replace the test bond field.");
            }
            try
            {
                restored.loadFastStart(invalidArchive);
            }
            catch (const std::invalid_argument&)
            {
                require(restored.spheres().size() == 0, "A rejected archive partially installed its model.");
                return;
            }
            require(false, "The solver accepted an invalid bond from a fast-start file.");
        };
        const std::int64_t masterIndex = 0;
        rejectInvalidBond("/state/sphere_sphere_bonds/slave_particle_index", H5T_NATIVE_INT64, &masterIndex);
        const double zeroArea = 0;
        rejectInvalidBond("/state/sphere_sphere_bonds/cross_section_area", H5T_NATIVE_DOUBLE, &zeroArea);
        restored.loadFastStart(archive);
        require(restored.spheres().size() == 2 && restored.levelSetParticles().size() == 1,
                "A valid mixed bond could not be restored after rejected archives.");
#endif
    }

    /// A partial calculation propagates its original failure and rolls back the clock.
    void checkCalculationFailure(const fs::path& root, DEMExecutionMode mode)
    {
        DEMSolverProbe solver(root, mode);
        solver.configure();
        solver.addSteps(1);
        solver.initialize();
        solver.step();
        solver.finalize();
        solver.failingStep_ = 2;
        solver.addSteps(1);
        solver.initialize();
        const auto expectCalculationError = [&](const auto& operation)
        {
            bool failed = false;
            try
            {
                operation();
            }
            catch (const std::runtime_error& error)
            {
                require(std::string_view(error.what()) == "Intentional load calculation error.",
                        "The calculation error was replaced.");
                failed = true;
            }
            require(failed && solver.state() == DEMSolverState::Stepping, "A partial step was resumed or published.");
        };
        expectCalculationError([&] { solver.step(); });
        expectCalculationError([&] { solver.step(); });
        expectCalculationError([&] { solver.finalize(); });
        expectCalculationError([&] { solver.writeAnimationFrame(); });
        expectCalculationError([&] { solver.run(); });
        require(solver.evaluatedSteps_ == std::vector<std::size_t>{0, 1, 1, 2},
                "The failed step was evaluated again or its initial loads were skipped.");
        require(solver.stepIndex() == 1 && solver.time() == k_timeStep, "A failed calculation changed step and time.");
        require(!fs::exists(root / "visualization/dem/step_000000000002.vtkhdf"), "A partial step was written.");
    }

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
    /// Reads actual values from a numeric HDF5 dataset written by the DEMSolver.
    std::vector<double> readValues(const fs::path& path, const char* name)
    {
        const outputDetail::File file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        const outputDetail::Dataset dataset{H5Dopen2(file.id(), name, H5P_DEFAULT)};
        const outputDetail::DataSpace space{H5Dget_space(dataset.id())};
        const auto count = H5Sget_simple_extent_npoints(space.id());
        require(count >= 0, "Could not read the dataset extent.");
        std::vector<double> values(static_cast<std::size_t>(count));
        if (!values.empty())
        {
            require(H5Dread(dataset.id(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0,
                    "Could not read the DEMSolver dataset.");
        }
        return values;
    }

    /// Reads an actual scalar metadata attribute from an HDF5 file or one of its groups.
    double readAttribute(const fs::path& path, const char* object, const char* name)
    {
        const outputDetail::File file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        const outputDetail::Attribute attribute{H5Aopen_by_name(file.id(), object, name, H5P_DEFAULT, H5P_DEFAULT)};
        double value{};
        require(H5Aread(attribute.id(), H5T_NATIVE_DOUBLE, &value) >= 0, "Could not read DEMSolver metadata.");
        return value;
    }

    /// Checks the pure DEM archive kind, saved clock and required model and state groups.
    void checkFastStartClock(const fs::path& path, std::size_t expectedStep)
    {
        require(fs::is_regular_file(path), "The completed run did not publish restart.fstart.");
        require(readAttribute(path, "/", "solver_kind") == 0, "A pure DEM archive must report the DEM solver kind.");
        require(readAttribute(path, "/simulation", "step_index") == static_cast<double>(expectedStep) &&
                isNearlyEqual(readAttribute(path, "/simulation", "time"), expectedStep * k_timeStep) &&
                readAttribute(path, "/simulation", "time_step") == k_timeStep,
                "The fast-start archive contains the wrong simulation clock.");
        const outputDetail::File file{H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        require(H5Lexists(file.id(), "/model", H5P_DEFAULT) > 0 && H5Lexists(file.id(), "/state", H5P_DEFAULT) > 0,
                "The archive did not save the model and dynamic state.");
    }

    using test::readAnimationScene;

    /// Checks the prescribed step-zero pose and contacts through animation readback.
    void checkPrescribedMotionOutput(const fs::path& root)
    {
        const auto frame = root / "visualization/dem/step_000000000000.vtkhdf";
        const auto points = readValues(frame, "/VTKHDF/spheres/Points");
        require(points.size() == 6 && points[3] == 3, "The initial animation contains the unmodified pose.");
        require(readValues(frame, "/ONDEM/Interactions/sphere_sphere_contact/normal_force").empty(),
                "The initial animation contains contacts from the unmodified pose.");
    }

    /// Rotating a contact normal preserves signed twist, spring energy and the conjugate torque.
    void checkTorsionHistory(const fs::path& root, DEMExecutionMode mode)
    {
        DEMSolverProbe solver(root, mode);
        solver.configure();
        solver.addSphere(0.25);
        solver.prescribedMotion_ = PrescribedMotion::RotateContactNormal;
        solver.setAnimationOutputIntervalSteps(1);
        AnimationOutputFields fields;
        fields.sphereRelatedContacts_.add<SphereRelatedContact::TorsionalSpringDeformationField>("twist");
        fields.sphereRelatedContacts_.add<SphereRelatedContact::TorsionalElasticEnergyField>("twist_energy");
        fields.sphereRelatedContacts_.add<SphereRelatedContact::TorqueField>("torque");
        solver.setAnimationOutputFields(fields);
        // The host motion callback rotates the contact normal on the second step.
        for (int completedSteps = 0; completedSteps < 2; ++completedSteps)
        {
            solver.addSteps(1);
            solver.initialize();
            solver.step();
            solver.writeAnimationFrame();
            solver.finalize();
        }

        const auto first = root / "visualization/dem/step_000000000001.vtkhdf";
        const auto second = root / "visualization/dem/step_000000000002.vtkhdf";
        const char* twistPath = "/ONDEM/Interactions/sphere_sphere_contact/twist";
        const char* energyPath = "/ONDEM/Interactions/sphere_sphere_contact/twist_energy";
        const auto initialTwist = readValues(first, twistPath);
        const auto rotatedTwist = readValues(second, twistPath);
        constexpr Real k_expectedTwist = -k_sphereRadius * k_timeStep;
        require(initialTwist.size() == 3 && isNearlyEqual(initialTwist[0], k_expectedTwist) &&
                rotatedTwist.size() == 3 && isNearlyEqual(rotatedTwist[0], 0) &&
                isNearlyEqual(rotatedTwist[1], k_expectedTwist), "Contact normal rotation lost the signed twist.");
        const auto initialEnergy = readValues(first, energyPath);
        const auto rotatedEnergy = readValues(second, energyPath);
        require(initialEnergy.size() == 1 && initialEnergy[0] > 0 && rotatedEnergy.size() == 1 &&
                isNearlyEqual(rotatedEnergy[0], initialEnergy[0]), "Contact normal rotation changed the elastic energy.");
        const auto torque = readValues(second, "/ONDEM/Interactions/sphere_sphere_contact/torque");
        require(torque.size() == 3 && isNearlyEqual(torque[1], -k_sphereRadius * k_torsionalStiffness * k_expectedTwist),
                "The restored torsional torque used the wrong axis or magnitude.");
    }

    /// Restores particle and spring states, then evaluates loads at the start of a new clock.
    void checkFastStart(const fs::path& root, DEMExecutionMode mode)
    {
        AnimationOutputFields fields;
        fields.sphereRelatedContacts_.add<SphereRelatedContact::TorsionalSpringDeformationField>("twist");
        const auto configureModel = [&](DEMSolverProbe& solver)
        {
            solver.configure();
            solver.addSphere(0.25);
            solver.addMovingLevelSet({1, 2, 3});
            solver.prescribedMotion_ = PrescribedMotion::RotateContactNormal;
            solver.setAnimationOutputIntervalSteps(1);
            solver.setAnimationOutputFields(fields);
        };
        const auto continuousDirectory = root / "continuous";
        DEMSolverProbe continuous(continuousDirectory, mode);
        configureModel(continuous);
        continuous.addSteps(1);
        continuous.run();
        continuous.prescribedMotion_ = PrescribedMotion::None;
        continuous.addSteps(1);
        continuous.run();

        const auto splitDirectory = root / "split";
        DEMSolverProbe split(splitDirectory, mode);
        configureModel(split);
        split.addSteps(1);
        split.run();
        const auto source = splitDirectory / "checkpoint/restart.fstart";
        checkFastStartClock(source, 1);
        require(!fs::exists(splitDirectory / "DEM.fstart"), "A new pure DEM run wrote the legacy checkpoint name.");

        const auto restoredDirectory = root / "restored";
        DEMSolverProbe restored(restoredDirectory, mode);
        restored.configureExecution();
        restored.setAnimationOutputIntervalSteps(1);
        restored.setAnimationOutputFields(fields);
        restored.loadFastStart(source);
        require(restored.stepIndex() == 0 && restored.time() == 0 && restored.spheres().size() == 2 &&
                restored.levelSetParticles().size() == 1,
                "Loading fast start did not restore the particles at step and time zero.");
        for (std::size_t row = 0; row < split.spheres().size(); ++row)
        {
            const auto& sourceSphere = split.spheres().host(row);
            const auto& copiedSphere = restored.spheres().host(row);
            require(sourceSphere.position() == copiedSphere.position() && sourceSphere.velocity() == copiedSphere.velocity() &&
                    sourceSphere.force() == copiedSphere.force() && sourceSphere.torque() == copiedSphere.torque(),
                    "Loading fast start changed an archived particle state.");
        }
        restored.run();
        require(!fs::exists(restoredDirectory) && restored.evaluatedSteps_.empty() &&
                restored.stepIndex() == 0 && restored.time() == 0,
                "A loaded model advanced or generated output before the caller scheduled new steps.");
        restored.addSteps(1);
        restored.run();
        checkFastStartClock(restoredDirectory / "checkpoint/restart.fstart", 1);
        const auto initialFrame = restoredDirectory / "visualization/dem/step_000000000000.vtkhdf";
        const auto expectedHostEvaluations = mode == DEMExecutionMode::Gpu
            ? std::vector<std::size_t>{0}
            : std::vector<std::size_t>{0, 1};
        require(restored.evaluatedSteps_ == expectedHostEvaluations &&
                readAttribute(initialFrame, "/ONDEM/Scene", "iteration") == 0 &&
                readAttribute(initialFrame, "/ONDEM/Scene", "time") == 0,
                "A loaded model must evaluate and write its first frame at step and time zero.");

        const auto twistPath = "/ONDEM/Interactions/sphere_sphere_contact/twist";
        const auto expected = readValues(continuousDirectory / "visualization/dem/step_000000000002.vtkhdf", twistPath);
        const auto actual = readValues(restoredDirectory / "visualization/dem/step_000000000001.vtkhdf", twistPath);
        require(actual.size() == 3 && expected.size() == 3 && norm(Vec3{actual[0], actual[1], actual[2]}) > 0 &&
                isNearlyEqual(actual[0], expected[0]) && isNearlyEqual(actual[1], expected[1]) &&
                isNearlyEqual(actual[2], expected[2]),
                "Fast start did not restore contact spring history through the next step.");
        const auto& expectedBody = continuous.levelSetParticles().host(0);
        const auto& actualBody = restored.levelSetParticles().host(0);
        require(norm(expectedBody.position() - actualBody.position()) < 1.e-12 &&
                norm(expectedBody.angularVelocity() - actualBody.angularVelocity()) < 1.e-12 &&
                isNearlyEqual(dot(expectedBody.orientation(), actualBody.orientation()), 1),
                "The resumed level-set body differs from the reinitialized live solver.");

        DEMSolverProbe loadSource(root / "load_source", mode);
        loadSource.configure();
        loadSource.addMovingLevelSet();
        loadSource.addSteps(1);
        loadSource.run();

        const auto loadSourceDirectory = root / "load_source";
        DEMSolverProbe refreshed(loadSourceDirectory, mode);
        refreshed.configureExecution();
        const auto published = loadSourceDirectory / "checkpoint/restart.fstart";
        refreshed.loadFastStart(published);
        refreshed.probeCouplingLoads_ = true;
        refreshed.addSteps(1);
        refreshed.initialize();
        checkFastStartClock(published, 1);
        refreshed.finalize();
        const auto& refreshedBody = refreshed.levelSetParticles().host(0);
        require(refreshed.stepIndex() == 0 && refreshed.time() == 0 &&
                refreshed.evaluatedSteps_ == std::vector<std::size_t>{0} &&
                refreshedBody.force() == k_levelSetLoads.externalForce_ + k_levelSetLoads.couplingForce_ &&
                refreshedBody.torque() == k_levelSetLoads.externalTorque_ + k_levelSetLoads.couplingTorque_,
                "Checkpoint initialization did not apply the new loads at zero time.");
        const auto levelSetPositions = readValues(
            loadSourceDirectory / "visualization/dem/step_000000000000.vtkhdf", "/VTKHDF/level_sets/Points");
        require(levelSetPositions.size() == 3 && levelSetPositions[1] == loadSource.levelSetParticles().host(0).position().y,
                "Restarting in the same output directory did not replace its old step-zero frame.");
    }

    /// Checks complete contact fields and the signed spring seed at a split step in all execution modes.
    void checkActiveContactFastStart(const fs::path& root, DEMExecutionMode mode)
    {
        DEMSolverProbe continuous(root / "continuous", mode);
        continuous.configureContactArchive();
        continuous.addSteps(1);
        continuous.run();
        continuous.addSteps(1);
        continuous.run();

        AnimationOutputFields contactFields;
        contactFields.sphereRelatedContacts_.add<Contact::ForceField>("force");
        contactFields.sphereRelatedContacts_.add<SphereRelatedContact::TorqueField>("torque");
        contactFields.sphereRelatedContacts_.add<SphereRelatedContact::SlidingSpringDeformationField>(
            "sliding_spring_deformation");
        contactFields.levelSetContacts_.add<Contact::ForceField>("force");
        contactFields.levelSetContacts_.add<LevelSetContact::TangentialSpringDeformationField>(
            "tangential_spring_deformation");

        DEMSolverProbe split(root / "split", mode);
        split.configureContactArchive();
        split.setAnimationOutputIntervalSteps(2);
        split.setAnimationOutputFields(contactFields);
        split.addSteps(1);
        split.run();
        const auto source = root / "split/checkpoint/restart.fstart";
        checkFastStartClock(source, 1);
        split.initialize();
        split.finalize();
        split.writeAnimationFrame();
        const auto refreshed = root / "split/visualization/dem/step_000000000001.vtkhdf";
        require(readAttribute(source, "/", "format_version") == 2, "Pure DEM must publish a version-two checkpoint.");

        constexpr const char* k_batches[] = {
            "sphere_sphere_contacts", "sphere_level_set_contacts", "level_set_level_set_contacts"};

        const auto invalidSource = root / "invalid.fstart";
        fs::copy_file(source, invalidSource);
        {
            const outputDetail::File file{H5Fopen(invalidSource.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
            const outputDetail::Dataset count{H5Dopen2(
                file.id(), "/state/sphere_sphere_contacts/owner_ranges/count", H5P_DEFAULT)};
            constexpr std::int64_t k_invalidCounts[]{1, 1, 0};
            require(H5Dwrite(count.id(), H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, k_invalidCounts) >= 0,
                    "Could not corrupt the active contact range fixture.");
        }
        DEMSolverProbe invalid(root / "invalid", mode);
        invalid.configureExecution();
        bool rejected = false;
        try
        {
            invalid.loadFastStart(invalidSource);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        require(rejected && invalid.stepIndex() == 0 && invalid.spheres().size() == 0,
                "Fast start must reject a corrupt contact range before publishing the model.");

        const auto copyDirectory = root / "copied";
        const auto copied = copyDirectory / "visualization/dem/step_000000000000.vtkhdf";
        DEMSolverProbe copy(copyDirectory, mode);
        copy.configureExecution();
        copy.setAnimationOutputFields(contactFields);
        copy.loadFastStart(source);
        const auto savedDistances = readValues(source, "/model/geometries/0/signed_distances/value");
        require(!savedDistances.empty() && savedDistances.size() == split.geometries().signedDistanceCount(0) &&
                    savedDistances.size() == copy.geometries().signedDistanceCount(0),
                "Fast-start signed-distance array size changed.");
        for (std::size_t sdfNodeIndex = 0; sdfNodeIndex < savedDistances.size(); ++sdfNodeIndex)
        {
            const Real originalDistance = split.geometries().signedDistance(0, sdfNodeIndex);
            require(savedDistances[sdfNodeIndex] == originalDistance &&
                        copy.geometries().signedDistance(0, sdfNodeIndex) == originalDistance,
                    "Fast-start changed a signed-distance sample.");
        }
        copy.initialize();
        copy.finalize();
        copy.writeAnimationFrame();
        require(copy.stepIndex() == 0 && copy.time() == 0 && copy.evaluatedSteps_ == std::vector<std::size_t>{0},
                "Inspecting restored active contacts must evaluate loads once at the new starting clock.");

        const auto restoredDirectory = root / "restored";
        DEMSolverProbe restored(restoredDirectory, mode);
        restored.configureExecution();
        restored.loadFastStart(source);
        restored.addSteps(1);
        restored.run();
        const auto expectedHostEvaluations = mode == DEMExecutionMode::Gpu
            ? std::vector<std::size_t>{0}
            : std::vector<std::size_t>{0, 1};
        require(restored.evaluatedSteps_ == expectedHostEvaluations,
                "Continuation did not evaluate loads from step zero.");

        const auto expected = root / "continuous/checkpoint/restart.fstart";
        const auto actual = restoredDirectory / "checkpoint/restart.fstart";
        checkFastStartClock(actual, 1);
        constexpr const char* k_frameBatches[] = {
            "sphere_sphere_contact", "sphere_level_set_contact", "level_set_level_set_contact"};
        const std::vector<double> ownerEnds[] = {{1, 1, 1}, {0, 0, 1}, {0, 1, 1}};
        const std::vector<double> ownerCounts[] = {{1, 0, 0}, {0, 0, 1}, {0, 1, 0}};
        constexpr const char* k_baseColumns[] = {
            "master_particle_index", "slave_particle_index", "force", "point", "normal", "overlap",
            "effective_mass", "normal_force_magnitude", "normal_elastic_energy"};
        constexpr const char* k_sphereColumns[] = {
            "torque", "effective_radius", "sliding_elastic_energy", "rolling_elastic_energy", "torsional_elastic_energy",
            "sliding_spring_deformation", "rolling_spring_deformation", "torsional_spring_deformation"};
        constexpr const char* k_levelSetColumns[] = {
            "global_surface_node_index", "area", "tangential_elastic_energy", "tangential_spring_deformation"};
        for (std::size_t batch = 0; batch < 3; ++batch)
        {
            const std::string group = std::string("/state/") + k_batches[batch];
            for (const auto& archive : {source, expected, actual})
            {
                require(readValues(archive, (group + "/owner_ranges/count").c_str()) == ownerCounts[batch] &&
                        readValues(archive, (group + "/owner_ranges/end_offset").c_str()) == ownerEnds[batch],
                        "A restored active contact has missing or incorrectly ordered owner ranges.");
            }
            const std::string frameGroup = std::string("/ONDEM/Interactions/") + k_frameBatches[batch];
            const auto checkRestoredColumn = [&](const char* column)
            {
                const auto dataset = frameGroup + "/" + column;
                require(readValues(refreshed, dataset.c_str()) == readValues(copied, dataset.c_str()),
                        ("The reinitialized contact differs at restart: " + dataset).c_str());
            };
            checkRestoredColumn("contact_point");
            checkRestoredColumn("normal");
            checkRestoredColumn("force");
            if (batch < 2)
            {
                checkRestoredColumn("torque");
                checkRestoredColumn("sliding_spring_deformation");
            }
            else
            {
                checkRestoredColumn("tangential_spring_deformation");
            }

            const auto checkColumn = [&](const char* column)
            {
                const auto dataset = group + "/contacts/" + column;
                require(readValues(expected, dataset.c_str()) == readValues(actual, dataset.c_str()),
                        ("The resumed active contact field differs from the reinitialized live solver: " + dataset).c_str());
            };
            for (const char* column : k_baseColumns)
            {
                checkColumn(column);
            }
            if (batch < 2)
            {
                for (const char* column : k_sphereColumns)
                {
                    checkColumn(column);
                }
            }
            else
            {
                for (const char* column : k_levelSetColumns)
                {
                    checkColumn(column);
                }
            }

            const auto checkNonzero = [&](const fs::path& archive, const char* column)
            {
                const auto values = readValues(archive, (group + "/contacts/" + column).c_str());
                require(std::any_of(values.begin(), values.end(), [](double value) { return value != 0; }),
                        "The contact archive fixture did not generate the expected nonzero state.");
            };
            for (const auto& archive : {source, actual})
            {
                for (const char* column : {"force", "point", "normal", "overlap", "effective_mass",
                                          "normal_force_magnitude", "normal_elastic_energy"})
                {
                    checkNonzero(archive, column);
                }
                if (batch < 2)
                {
                    for (const char* column : {"torque", "sliding_spring_deformation", "rolling_spring_deformation",
                                              "torsional_spring_deformation"})
                    {
                        checkNonzero(archive, column);
                    }
                }
                else
                {
                    checkNonzero(archive, "tangential_spring_deformation");
                }
            }
        }

        for (const char* bodyTable : {"spheres", "level_set_particles"})
        {
            for (const char* column : {"position", "orientation", "velocity", "angular_velocity", "force", "torque"})
            {
                const auto dataset = std::string("/state/") + bodyTable + '/' + column;
                require(readValues(expected, dataset.c_str()) == readValues(actual, dataset.c_str()),
                        "Active contact restart changed the completed rigid-body state.");
            }
        }
    }

    /// Compares automatic intermediate frames with the same step after full finalization.
    void checkAnimationColumns(const fs::path& root, DEMExecutionMode mode)
    {
        const auto runCase = [&](const fs::path& directory, std::size_t steps, bool addFields)
        {
            DEMSolverProbe solver(directory, mode);
            solver.configureContactArchive();
            BondMaterial material;
            material.setYoungModulus(20000);
            material.setPoissonRatio(0.25);
            Bond bond;
            bond.setReferenceLength(0.25);
            bond.setParticlePair(solver.spheres(), {}, -Vec3::unitX(), 0, 1);
            bond.setBondMaterialIndexAndCrossSectionArea(material, static_cast<int>(solver.add(material)), 0.1);
            bond.setStiffness(100, 10, 1, 1);
            solver.add(bond);
            if (addFields)
            {
                AnimationOutputFields fields;
                fields.spheres_.add<PointMass::ForceField>("force");
                fields.levelSetParticles_.add<RigidBody::AngularVelocityField>("spin");
                fields.sphereRelatedContacts_.add<SphereRelatedContact::SlidingSpringDeformationField>("sliding");
                fields.levelSetContacts_.add<LevelSetContact::TangentialSpringDeformationField>("tangential");
                fields.bonds_.add<Bond::ForceField>("force");
                solver.setAnimationOutputFields(fields);
            }
            solver.setAnimationOutputIntervalSteps(1);
            solver.addSteps(steps);
            solver.run();
            return directory / "visualization/dem/step_000000000001.vtkhdf";
        };
        const auto reference = runCase(root / "finalized", 1, true);
        const auto defaults = runCase(root / "defaults", 2, false);
        const auto extended = runCase(root / "extended", 2, true);
        const auto compare = [&](const fs::path& frame, const std::string& column)
        {
            const auto expected = readValues(reference, column.c_str());
            require(!expected.empty() && readValues(frame, column.c_str()) == expected,
                    ("Stale or missing automatic frame field: " + column).c_str());
        };

        for (const auto& frame : {defaults, extended})
        {
            for (const auto* column : {"spheres/Points", "spheres/PointData/velocity", "spheres/PointData/radius",
                                       "level_sets/Points", "level_sets/PointData/velocity",
                                       "level_sets/PointData/orientation", "level_sets/PointData/geometry_id"})
            {
                compare(frame, std::string("/VTKHDF/") + column);
            }
            for (const auto* batch : {"sphere_sphere_contact", "sphere_level_set_contact", "level_set_level_set_contact"})
            {
                for (const auto* column : {"id1", "id2", "contact_point", "normal", "normal_force"})
                {
                    compare(frame, std::string("/ONDEM/Interactions/") + batch + "/" + column);
                }
            }
            for (const auto* column : {"id1", "id2", "bond_point", "normal", "damage_factor"})
            {
                compare(frame, std::string("/ONDEM/Interactions/sphere_sphere_bond/") + column);
            }
        }
        compare(extended, "/fundem_gamma/particle_fields/spheres/force");
        compare(extended, "/fundem_gamma/particle_fields/level_sets/spin");
        compare(extended, "/ONDEM/Interactions/sphere_sphere_contact/sliding");
        compare(extended, "/ONDEM/Interactions/sphere_level_set_contact/sliding");
        compare(extended, "/ONDEM/Interactions/level_set_level_set_contact/tangential");
        compare(extended, "/ONDEM/Interactions/sphere_sphere_bond/force");
    }

    /// Checks animation cadence, initial loads and the archive written at the end of each successful run.
    void checkScheduledOutputs(const fs::path& root, DEMExecutionMode mode)
    {
        {
            const auto initializationOnly = root / "initialize_only";
            DEMSolverProbe solver(initializationOnly, mode);
            solver.configure();
            solver.initialize();
            require(!fs::exists(initializationOnly / "checkpoint/restart.fstart") &&
                    fs::is_regular_file(initializationOnly / "visualization/dem/geometry.vtkhdf") &&
                    !fs::exists(initializationOnly / "visualization/dem/step_000000000000.vtkhdf"),
                    "Initialization with no remaining steps must write only the animation geometry.");
            require(solver.evaluatedSteps_ == std::vector<std::size_t>{0},
                    "Explicit initialization with no remaining steps did not evaluate loads.");
            solver.finalize();
            solver.addSteps(1);
            solver.run();
            const auto expectedHostEvaluations = mode == DEMExecutionMode::Gpu
                ? std::vector<std::size_t>{0, 0}
                : std::vector<std::size_t>{0, 0, 1};
            require(solver.evaluatedSteps_ == expectedHostEvaluations &&
                    fs::is_regular_file(initializationOnly / "visualization/dem/step_000000000000.vtkhdf"),
                    "Preparing without steps prevented the first run from evaluating or recording its initial state.");
        }

        {
            const auto initializationOutput = root / "initialize_with_steps";
            DEMSolverProbe solver(initializationOutput, mode);
            solver.configure();
            solver.addSteps(2);
            solver.initialize();
            const auto visualization = initializationOutput / "visualization";
            require(solver.stepIndex() == 0 && solver.evaluatedSteps_ == std::vector<std::size_t>{0} &&
                    !fs::exists(initializationOutput / "checkpoint/restart.fstart") &&
                    fs::is_regular_file(visualization / "dem/step_000000000000.vtkhdf"),
                    "Initialization did not evaluate and publish the initial frame before stepping.");
            solver.finalize();
            solver.initialize();
            require(solver.evaluatedSteps_ == std::vector<std::size_t>{0, 0},
                    "Repeated initialization did not evaluate the initial loads again.");

            solver.step();
            require(solver.evaluatedSteps_ == std::vector<std::size_t>{0, 0, 1} &&
                    readAnimationScene(visualization).find("dem/step_000000000000.vtkhdf") != std::string::npos,
                    "The first step did not reuse the loads evaluated during initialization.");
            solver.finalize();
            require(solver.state() == DEMSolverState::Configurating && solver.stepIndex() == 1 &&
                    isNearlyEqual(solver.spheres().host(0).position().y, k_timeStep),
                    "Direct finalization during Stepping failed to publish the completed step.");
            require(!fs::exists(initializationOutput / "checkpoint/restart.fstart") &&
                    !fs::exists(visualization / "dem/step_000000000001.vtkhdf"),
                    "Direct finalization wrote unscheduled output.");
            solver.addSphere(3);
            require(solver.spheres().size() == 2, "Direct finalization did not unlock model additions.");

            bool finalizedAgain = false;
            try
            {
                solver.finalize();
                finalizedAgain = true;
            }
            catch (const std::logic_error&)
            {
            }
            require(!finalizedAgain, "Direct finalization must require Stepping.");
        }

        {
            const auto interrupted = root / "interrupted_animation";
            const auto visualization = interrupted / "visualization";
            const auto blocker = visualization / "dem/step_000000000002.vtkhdf.tmp";
            DEMSolverProbe solver(interrupted, mode);
            solver.configure();
            solver.setAnimationOutputIntervalSteps(1);
            solver.frameBlocker_ = blocker;
            solver.addSteps(3);
            bool interruptedAtFrame = false;
            try
            {
                solver.run();
            }
            catch (const std::runtime_error&)
            {
                interruptedAtFrame = true;
            }
            require(interruptedAtFrame && solver.stepIndex() == 2 && solver.state() == DEMSolverState::Configurating,
                    "An interrupted animation did not finish its completed step.");
            const auto preview = readAnimationScene(visualization);
            require(fs::is_regular_file(visualization / "dem/step_000000000001.vtkhdf") &&
                    preview.find("dem/step_000000000000.vtkhdf") != std::string::npos &&
                    preview.find("dem/step_000000000001.vtkhdf") == std::string::npos,
                    "An automatic intermediate frame rewrote the initial ParaView preview.");
            require(fs::remove(blocker), "Could not unblock the manual animation frame.");
            solver.writeAnimationFrame();
            const auto refreshed = readAnimationScene(visualization);
            require(refreshed.find("dem/step_000000000001.vtkhdf") != std::string::npos &&
                    refreshed.find("dem/step_000000000002.vtkhdf") != std::string::npos,
                    "Manual output did not publish all available frames in the ParaView scene.");
            require(fs::remove(visualization / "scene.pvsm"), "Could not remove the test scene.");
            solver.writeAnimationFrame();
            require(readAnimationScene(visualization) == refreshed,
                    "An explicit refresh of an existing frame did not restore the scene.");
        }

        {
            const auto sceneOutput = root / "scene_before_finalize";
            DEMSolverProbe solver(sceneOutput, mode);
            solver.configure();
            solver.setAnimationOutputIntervalSteps(1);
            solver.addSteps(2);
            solver.failingStep_ = 2;
            solver.initialize();
            solver.step();
            solver.writeAnimationFrame();
            try
            {
                solver.step();
            }
            catch (const std::runtime_error& error)
            {
                require(std::string_view(error.what()) == "Intentional load calculation error.",
                        "The per-frame scene test encountered an unexpected failure.");
            }
            const auto sceneXml = readAnimationScene(sceneOutput / "visualization");
            require(solver.stepIndex() == 1 && solver.state() == DEMSolverState::Stepping &&
                    sceneXml.find("dem/step_000000000001.vtkhdf") != std::string::npos &&
                    sceneXml.find("dem/step_000000000002.vtkhdf") == std::string::npos,
                    "The scene must include each completed frame before run finalization.");
        }

        const auto visualization = root / "visualization";
        fs::create_directories(visualization / "dem");
        const auto staleFrame = visualization / "dem/stale.vtkhdf";
        std::ofstream(staleFrame) << "Old animation frame.";
        const auto staleModel = root / "model/init_000001_step_000000000000/old_model.h5";
        fs::create_directories(staleModel.parent_path());
        std::ofstream(staleModel) << "Old fixed model.";
        const auto staleDirectory = root / "old_output";
        fs::create_directories(staleDirectory);
        std::ofstream(staleDirectory / "old_data.txt") << "Old output.";
        const auto staleFile = root / "old_data.txt";
        std::ofstream(staleFile) << "Old output at the root.";

        DEMSolverProbe solver(root, mode);
        solver.configure();
        solver.addSphere(0.25);
        solver.addMovingLevelSet();
        solver.setAnimationOutputIntervalSteps(3);
        AnimationOutputFields fields;
        fields.spheres_.add<PointMass::InverseMassField>("inverse_mass");
        solver.setAnimationOutputFields(fields);
        solver.addSteps(4);
        solver.run();

        // GPU run() evaluates initial loads on the host, then advances on the device even across frames.
        const auto expectedHostEvaluations = mode == DEMExecutionMode::Gpu
            ? std::vector<std::size_t>{0}
            : std::vector<std::size_t>{0, 1, 2, 3, 4};
        require(solver.evaluatedSteps_ == expectedHostEvaluations,
                "Unexpected host load callbacks during a run across frame boundaries.");
        require(!fs::exists(staleFrame) && !fs::exists(staleModel) &&
                !fs::exists(staleDirectory) && !fs::exists(staleFile),
                "The first initialization retained old output.");
        const auto archive = root / "checkpoint/restart.fstart";
        const auto stepThree = visualization / "dem/step_000000000003.vtkhdf";
        checkFastStartClock(archive, 4);
        require(fs::is_regular_file(visualization / "dem/geometry.vtkhdf"), "The shared geometry library is missing.");
        require(fs::is_regular_file(visualization / "dem/step_000000000000.vtkhdf"), "The step-zero frame is missing.");
        require(!fs::exists(visualization / "sph") && !fs::exists(visualization / "dem/dem.vtkhdf.series"),
                "Pure DEM output must use its frame list without a coupled series.");
        require(!fs::exists(root / "state") && !fs::exists(root / "model"),
                "The solver created legacy periodic State directories.");
        require(!fs::exists(visualization / "dem/step_000000000002.vtkhdf") &&
                !fs::exists(visualization / "dem/step_000000000004.vtkhdf"), "Animation output ignored its interval.");
        const auto frameZeroNormalForce = readValues(visualization / "dem/step_000000000000.vtkhdf",
            "/ONDEM/Interactions/sphere_sphere_contact/normal_force");
        require(frameZeroNormalForce.size() == 1 && isNearlyEqual(frameZeroNormalForce[0], -500),
                "The step-zero animation omitted its signed contact force.");

        const auto spherePositions = readValues(stepThree, "/VTKHDF/spheres/Points");
        const auto levelSetPositions = readValues(stepThree, "/VTKHDF/level_sets/Points");
        const auto inverseMasses = readValues(stepThree, "/fundem_gamma/particle_fields/spheres/inverse_mass");
        require(spherePositions.size() == 6 && isNearlyEqual(spherePositions[1], 3 * k_timeStep),
                "The animation contains stale sphere positions.");
        require(levelSetPositions.size() == 3 && isNearlyEqual(levelSetPositions[1], 3 + 6 * k_timeStep),
                "The animation contains stale level-set positions.");
        require(inverseMasses.size() == 2 && isNearlyEqual(inverseMasses[0], solver.spheres().host(0).inverseMass()),
                "The registered extra animation field is missing or wrong.");
        require(readAttribute(stepThree, "/ONDEM/Scene", "iteration") == 3 &&
                isNearlyEqual(readAttribute(stepThree, "/ONDEM/Scene", "time"), 3 * k_timeStep),
                "The animation clock is inconsistent with the step.");

        require(fs::remove(visualization / "scene.pvsm"), "Could not remove the existing scene before continuation.");
        solver.addSphere(3);
        levelset::PlaneWall plane(Vec3::unitZ(), 1);
        plane.buildLevelsetGrid(Real{1.25});
        solver.add(plane);
        solver.addSteps(1);
        solver.run();
        const auto geometryPath = visualization / "dem/geometry.vtkhdf";
        checkFastStartClock(archive, 5);
        require(!fs::exists(visualization / "dem/step_000000000005.vtkhdf"),
                "An off-interval run wrote an unscheduled frame.");
        require(readAnimationScene(visualization).find("dem/step_000000000003.vtkhdf") != std::string::npos,
                "Run finalization must republish the saved frames even when no new frame is due.");
        require(!readValues(geometryPath, "/VTKHDF/geometry_1/Points").empty(),
                "Initialization did not refresh the geometry library before the next scheduled frame.");

        solver.addSteps(1);
        solver.run();
        checkFastStartClock(archive, 6);
        const auto stepSix = visualization / "dem/step_000000000006.vtkhdf";
        require(readValues(stepSix, "/VTKHDF/spheres/Points").size() == 9 &&
                readAttribute(stepSix, "/ONDEM/Scene", "iteration") == 6 &&
                isNearlyEqual(readAttribute(stepSix, "/ONDEM/Scene", "time"), 6 * k_timeStep),
                "A continuation frame lost its new particles or global clock.");
        const auto sceneXml = readAnimationScene(visualization);
        require(sceneXml.find("dem/geometry.vtkhdf") != std::string::npos &&
                sceneXml.find("dem/step_000000000000.vtkhdf") != std::string::npos &&
                sceneXml.find("dem/step_000000000003.vtkhdf") != std::string::npos &&
                sceneXml.find("dem/step_000000000006.vtkhdf") != std::string::npos &&
                sceneXml.find("dem/step_000000000005.vtkhdf") == std::string::npos,
                "The ParaView scene must reference only the saved frames, including frames from continuations.");
    }

    /// Output errors preserve the completed step, finalize the model and leave missing samples unscheduled.
    void checkOutputFailure(const fs::path& root, DEMExecutionMode mode)
    {
        {
            const auto initialOutput = root / "initial";
            const auto visualization = initialOutput / "visualization";
            const auto blocker = visualization / "dem/step_000000000000.vtkhdf.tmp";
            DEMSolverProbe solver(initialOutput, mode);
            solver.configure();
            solver.setAnimationOutputIntervalSteps(1);
            solver.frameBlocker_ = blocker;
            solver.addSteps(1);

            bool failed = false;
            try
            {
                solver.run();
            }
            catch (const std::runtime_error&)
            {
                failed = true;
            }
            require(failed && solver.state() == DEMSolverState::Configurating &&
                    solver.stepIndex() == 0 && solver.time() == 0 &&
                    !fs::exists(initialOutput / "checkpoint/restart.fstart"),
                    "A step-zero animation failure did not finalize the DEMSolver at step zero.");
            require(fs::remove(blocker), "Could not remove the step-zero animation blocker.");

            solver.run();
            checkFastStartClock(initialOutput / "checkpoint/restart.fstart", 1);
            require(solver.stepIndex() == 1 &&
                    fs::is_regular_file(visualization / "dem/step_000000000000.vtkhdf") &&
                    fs::is_regular_file(visualization / "dem/step_000000000001.vtkhdf"),
                    "Retrying the first step did not record its initial and completed frames.");
        }

        DEMSolverProbe solver(root, mode);
        solver.configure();
        solver.addSphere(0.25);
        solver.addMovingLevelSet();
        solver.setAnimationOutputIntervalSteps(1);
        solver.addSteps(1);
        solver.run();

        const auto archive = root / "checkpoint/restart.fstart";
        checkFastStartClock(archive, 1);
        const auto geometryBlocker = root / "visualization/dem/geometry.vtkhdf.tmp";
        std::ofstream(geometryBlocker) << "Intentional geometry file collision.";
        require(fs::is_regular_file(geometryBlocker), "Could not block the geometry library output.");
        solver.addSteps(1);
        bool initializationFailed = false;
        try
        {
            solver.run();
        }
        catch (const std::runtime_error&)
        {
            initializationFailed = true;
        }
        require(initializationFailed && solver.state() == DEMSolverState::Configurating && solver.stepIndex() == 1,
                "A geometry write failure advanced integration.");
        checkFastStartClock(archive, 1);
        require(fs::remove(geometryBlocker), "Could not remove the geometry library blocker.");

        const auto frame = root / "visualization/dem/step_000000000002.vtkhdf";
        const auto blocker = fs::path(frame.string() + ".tmp");
        std::ofstream(blocker) << "Intentional file collision.";
        require(fs::is_regular_file(blocker), "Could not block the animation output.");
        bool failed = false;
        try
        {
            solver.run();
        }
        catch (const std::runtime_error&)
        {
            failed = true;
        }
        require(failed && solver.state() == DEMSolverState::Configurating && solver.stepIndex() == 2 &&
                isNearlyEqual(solver.time(), 2 * k_timeStep) &&
                isNearlyEqual(solver.spheres().host(0).position().y, 2 * k_timeStep),
                "The output failure did not finalize the completed step.");
        solver.addSphere(3);
        require(solver.spheres().size() == 3, "Finalizing an output failure did not unlock model additions.");
        require(!fs::exists(frame), "The failed animation frame was published.");
        checkFastStartClock(archive, 1);
        const auto evaluations = solver.evaluatedSteps_;
        require(fs::remove(blocker), "Could not remove the output blocker.");
        solver.addSteps(0);
        solver.run();
        require(solver.state() == DEMSolverState::Configurating && solver.stepIndex() == 2 &&
                solver.evaluatedSteps_ == evaluations && !fs::exists(frame),
                "A run with no remaining steps attempted to replay the failed output.");
        checkFastStartClock(archive, 1);

        solver.addSteps(1);
        solver.run();
        require(solver.stepIndex() == 3 && !fs::exists(frame) &&
                fs::is_regular_file(root / "visualization/dem/step_000000000003.vtkhdf"),
                "The DEMSolver did not continue at the next step after the output failure.");
        checkFastStartClock(archive, 3);
    }
#endif
} // namespace

int main(int argc, char** argv)
{
    const TemporaryDirectory temporary;
    if (argc == 1)
    {
        checkEmptyRun(temporary.path_ / "empty", DEMExecutionMode::Cpu);
#if !FUNDEMGAMMA_HAS_CUDA
        for (const auto mode : {DEMExecutionMode::Gpu, DEMExecutionMode::Hybrid})
        {
            DEMSolverProbe unsupported(temporary.path_ / "unsupported_backend", mode);
            bool rejected = false;
            try
            {
                unsupported.configure();
            }
            catch (const std::logic_error& error)
            {
                rejected = std::string_view(error.what()).find("CUDA") != std::string_view::npos;
            }
            require(rejected, "A CPU-only DEMSolver must reject CUDA execution modes.");
        }
#endif
        checkSdfGridBoundaryClearance(temporary.path_ / "boundary_clearance");
        checkLevelSetOverlapForces(temporary.path_ / "level_set_overlap", DEMExecutionMode::Cpu);
        checkNewModelForces(temporary.path_ / "new_model", DEMExecutionMode::Cpu);
        checkCouplingLoads(temporary.path_ / "coupling_loads", DEMExecutionMode::Cpu);
        checkBondMaterial(temporary.path_ / "bond_material", DEMExecutionMode::Cpu);
        checkPrescribedMotion(temporary.path_ / "prescribed_motion", DEMExecutionMode::Cpu);
        checkTorqueFreeRotation(temporary.path_ / "torque_free", DEMExecutionMode::Cpu);
        checkCalculationFailure(temporary.path_ / "calculation_failure", DEMExecutionMode::Cpu);
        return 0;
    }

    require(argc == 2 || argc == 3, "Select one DEMSolver backend and an optional test group.");
    const std::string_view backend(argv[1]);
    require(backend == "cpu" || backend == "gpu" || backend == "hybrid", "Unknown DEMSolver backend.");
    const DEMExecutionMode mode = backend == "cpu" ? DEMExecutionMode::Cpu :
        (backend == "gpu" ? DEMExecutionMode::Gpu : DEMExecutionMode::Hybrid);
    if (argc == 3)
    {
        require(std::string_view(argv[2]) == "coupling", "Unknown DEMSolver test group.");
        checkLevelSetOverlapForces(temporary.path_ / "level_set_overlap", mode);
        checkCouplingLoads(temporary.path_ / "coupling_loads", mode);
        return 0;
    }

#if defined(FUNDEMGAMMA_TEST_HAS_HDF5)
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    checkEmptyRun(temporary.path_ / "empty", mode);
    checkScheduledOutputs(temporary.path_ / "scheduled", mode);
    checkAnimationColumns(temporary.path_ / "animation_columns", mode);
    checkNewModelForces(temporary.path_ / "new_model", mode);
    checkPrescribedMotion(temporary.path_ / "prescribed_motion", mode);
    checkPrescribedMotionOutput(temporary.path_ / "prescribed_motion");
    checkTorqueFreeRotation(temporary.path_ / "torque_free", mode);
    checkTorsionHistory(temporary.path_ / "torsion_history", mode);
    if (mode != DEMExecutionMode::Cpu)
    {
        checkBondMaterial(temporary.path_ / "bond_material", mode);
    }
    checkFastStart(temporary.path_ / "fast_start", mode);
    checkActiveContactFastStart(temporary.path_ / "active_contact_fast_start", mode);
    checkOutputFailure(temporary.path_ / "output_failure", mode);
    checkCalculationFailure(temporary.path_ / "calculation_failure", mode);
#else
    require(false, "This DEMSolver test was compiled without HDF5.");
#endif
}
