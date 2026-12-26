/// @file DEMSolver.h
#pragma once

#include "data/AnimationOutput.h"
#include "data/HostDeviceStorage.h"
#include "geometry/storage/GeometryStorage.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedVerletStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "interaction/types/Bond.h"
#include "material/storage/BondMaterialStorage.h"
#include "material/storage/LevelSetContactMaterialStorage.h"
#include "material/storage/LinearContactMaterialStorage.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "math/Constants.h"
#include "math/FixedArray.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"
#include "spatialGrid/storage/SpatialGridStorage.h"

#if FUNDEMGAMMA_HAS_CUDA
#include "execution/gpu/CudaSolverGraph.h"

#include <cuda_runtime_api.h>
#include <functional>
#include <memory>
#endif

#include <cstddef>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace fundem
{
    class FastStartFile;
    struct FastStartData;
    /// Borrows the kinematic fields available before grid mapping and contact search.
    /// @tparam t_particle Host particle record supplying the four kinematic fields.
    template <class t_particle>
    class DEMParticleMotionHost
    {
    public:
        /// Constructs an empty view when this backend owns no rows.
        DEMParticleMotionHost() = default;

        /// References one particle's writable kinematics.
        class Row
        {
        public:
            Vec3& position_;
            Quaternion& orientation_;
            Vec3& velocity_;
            Vec3& angularVelocity_;
        };

        std::size_t size_{0}; ///< Number of particles available in the callback.

        /// Returns the kinematics of an existing host particle.
        /// @throws std::out_of_range if the index is outside the view.
        Row operator[](std::size_t particleIndex) const
        {
            if (!particles_)
            {
                throw std::out_of_range("The host particle motion view is empty.");
            }
            t_particle& particle = particles_->host(particleIndex);
            return {particle.*PointMass::k_positionMember, particle.*RigidBody::k_orientationMember,
                    particle.*PointMass::k_velocityMember, particle.*RigidBody::k_angularVelocityMember};
        }

    private:
        friend class DEMSolver;

        /// Borrows the complete table for the duration of one callback.
        explicit DEMParticleMotionHost(HostDeviceStorage<t_particle>& particles) noexcept
            : size_(particles.size()), particles_(&particles)
        {
        }

        HostDeviceStorage<t_particle>* particles_{nullptr};
    };

    /// Borrows read-only kinematics and writable loads for one external-load callback.
    /// Row references remain valid for the callback while the owning host table stays unchanged.
    /// @tparam t_particle Host particle record exposing the position, orientation, velocities and loads.
    template <class t_particle>
    class DEMParticleStatesHost
    {
    public:
        /// Constructs an empty view when this backend owns no rows.
        DEMParticleStatesHost() = default;

        /// References the kinematics and editable loads of one particle in the borrowed host table.
        class Row
        {
        public:
            const Vec3& position_;
            const Quaternion& orientation_;
            const Vec3& velocity_;
            const Vec3& angularVelocity_;
            Vec3& force_;
            Vec3& torque_;
        };

        std::size_t size_{0}; ///< Number of particles in this evaluation.

        /// Returns the current state of an existing host particle without copying it.
        /// @throws std::out_of_range if the view is empty or the index is outside the host table.
        Row operator[](std::size_t particleIndex) const
        {
            if (!particles_)
            {
                throw std::out_of_range("The host particle view is empty.");
            }
            t_particle& particle = particles_->host(particleIndex);
            return {particle.*PointMass::k_positionMember, particle.*RigidBody::k_orientationMember,
                    particle.*PointMass::k_velocityMember, particle.*RigidBody::k_angularVelocityMember,
                    particle.*PointMass::k_forceMember, particle.*RigidBody::k_torqueMember};
        }

    private:
        friend class DEMSolver;

        /// Borrows the complete table for the duration of one callback.
        explicit DEMParticleStatesHost(HostDeviceStorage<t_particle>& particles) noexcept
            : size_(particles.size()), particles_(&particles)
        {
        }

        HostDeviceStorage<t_particle>* particles_{nullptr};
    };

#if FUNDEMGAMMA_HAS_CUDA
    /// Borrows writable device kinematics before grid mapping and contact search.
    /// @tparam t_particleStorage Device-backed particle storage with all four kinematic fields.
    template <class t_particleStorage>
    using DEMParticleMotionDevice = typename t_particleStorage::template FieldView<
        PointMass::PositionField, RigidBody::OrientationField,
        PointMass::VelocityField, RigidBody::AngularVelocityField>;

    /// Borrows read-only device kinematics and writable device loads after force assembly.
    /// @tparam t_particleStorage Device-backed particle storage with kinematics and load columns.
    template <class t_particleStorage>
    class DEMParticleStatesDevice
    {
        using MotionFields = typename t_particleStorage::template ConstFieldView<
            PointMass::PositionField, RigidBody::OrientationField,
            PointMass::VelocityField, RigidBody::AngularVelocityField>;
        using LoadFields = typename t_particleStorage::template FieldView<
            PointMass::ForceField, RigidBody::TorqueField>;

    public:
        std::size_t size_{0}; ///< Number of particles available in the callback.

        /// Constructs an empty view when this backend handles no particles of this type.
        DEMParticleStatesDevice() = default;

        /// Binds read-only kinematics and writable loads to the same device rows.
        explicit DEMParticleStatesDevice(t_particleStorage& particles)
            : DEMParticleStatesDevice(
                MotionFields::fromStorage(particles), LoadFields::fromStorage(particles))
        {
        }

        /// Borrows kinematic and load columns belonging to the same particle rows.
        DEMParticleStatesDevice(const MotionFields& motion, const LoadFields& loads) noexcept
            : size_(loads.size_), motion_(motion), loads_(loads)
        {
        }

        /// Returns a device pointer with the access mode of the selected field.
        /// @tparam t_field Kinematic or load field exposed by the view.
        template <class t_field>
        __host__ __device__ auto fieldData() const noexcept
        {
            if constexpr (std::is_same_v<t_field, PointMass::ForceField> ||
                std::is_same_v<t_field, RigidBody::TorqueField>)
            {
                return loads_.template fieldData<t_field>();
            }
            else
            {
                return motion_.template fieldData<t_field>();
            }
        }

    private:
        MotionFields motion_;
        LoadFields loads_;
    };
#endif

    /// Selects where particle motion and interactions are evaluated.
    enum class DEMExecutionMode
    {
        Cpu,    ///< Runs both particle populations and their interactions on the host.
        Gpu,    ///< Runs both particle populations and their interactions on one GPU.
        Hybrid  ///< Integrates spheres on the GPU and level-set particles on the CPU.
    };

    /// Tracks whether the solver can be configured or is ready to step or finalize.
    enum class DEMSolverState
    {
        Configurating, ///< The model can be configured and needs its working tables prepared.
        Stepping,      ///< The initialized model can advance or finalize.
    };

    /// Owns the model and its working tables for CPU and single-device execution.
    /// Configuration and table sizes are fixed between initialization and finalization.
    class DEMSolver
    {
    public:
        /// Releases the model and its working storage, including for derived solvers.
        virtual ~DEMSolver() = default;
        /// Defines the model using this solver's protected configuration and storage accessors.
        virtual void configure() = 0;
        /// Restores a saved model and its boundary settings into a fresh solver with step and time zero.
        /// Schedule the new run with addSteps().
        void loadFastStart(const std::filesystem::path& path);
        /// Prepares the host and device tables and evaluates the current loads before stepping.
        /// In HDF5 builds, prepares the output and writes the initial animation frame at step zero.
        virtual void initialize();
        /// Publishes device results on the host and returns from Stepping to Configurating.
        /// Unlocks model additions and ordinary solve settings after downloading succeeds.
        void finalize();
        /// Initializes the solver, advances to the stopping step and writes scheduled output.
        /// Standalone GPU DEM advances on the device to the next frame or stopping step.
        /// CPU, Hybrid and SPH–DEM call virtual step() for each integration step.
        /// Finalizes the completed step and propagates a scheduled output failure.
        /// Returns in Configurating when there are no steps left to advance.
        virtual void run();
        /// Returns the current lifecycle state of this solver.
        DEMSolverState state() const noexcept
        {
            return state_;
        }

    protected:
        /// Borrows the read-only particle material table used by the model.
        const ParticleMaterialStorage& particleMaterials() const noexcept
        {
            return particleMaterials_;
        }
        /// Borrows the read-only material table for persistent bonds.
        const BondMaterialStorage& bondMaterials() const noexcept
        {
            return bondMaterials_;
        }
        /// Borrows the read-only table of shared level-set shapes.
        const GeometryStorage& geometries() const noexcept
        {
            return geometries_;
        }
        /// Borrows the read-only sphere table. GPU results reach its host rows on download.
        const SphereStorage& spheres() const noexcept
        {
            return spheres_;
        }
        /// Borrows the read-only level-set particle table. GPU results reach its host rows on download.
        const LevelSetParticleStorage& levelSetParticles() const noexcept
        {
            return levelSetParticles_;
        }

        /// Registers a particle material. Add overloads require the configuration to be unlocked.
        /// Add referenced materials, geometries and particles before adding the records that use them.
        /// Returns the row assigned by the corresponding storage.
        std::size_t add(const ParticleMaterial& particleMaterial);
        /// Registers a bond material and returns its row index.
        std::size_t add(const BondMaterial& bondMaterial);
        /// Sets the linear law for a pair of existing particle materials and returns its table index.
        std::size_t add(const LinearContactMaterial& contactMaterial);
        /// Sets the level-set law for a pair of existing particle materials and returns its table index.
        std::size_t add(const LevelSetContactMaterial& contactMaterial);
        /// Stores a level-set shape and its samples and returns the geometry index.
        int add(const GeometryInput& geometry);
        /// Appends a sphere bound to a material in this solver and returns its particle row.
        std::size_t add(const Sphere& sphere);
        /// Appends a particle bound to a geometry and material in this solver and returns its row.
        std::size_t add(const LevelSetParticle& particle);
        /// Adds a bound bond to the interaction table identified by its particle pair type.
        /// @throws std::out_of_range if an endpoint or the bond material has no row in this solver.
        std::size_t add(const Bond& bond);
        /// Sets the stopping step to the current step index plus the requested number of steps.
        void addSteps(std::size_t stepCount);

        /// Selects host-only execution and sets the positive OpenMP thread count.
        void setExecutionCpu(int cpuThreadCount);
        /// Selects one GPU. Standalone DEM run() uses recorded motion and load kernels.
        /// Use initialize(), explicit step() calls and finalize() for per-step host callbacks.
        /// @throws std::logic_error if the build does not support CUDA execution.
        void setExecutionGpu(int gpuDeviceId);
        /// Selects the specified CUDA device and sets the positive OpenMP thread count for host work.
        /// @throws std::logic_error if the build does not support CUDA execution.
        void setExecutionHybrid(int cpuThreadCount, int gpuDeviceId);
        /// Sets the search bounds [m] before the first successful initialization. Restored periodic bounds stay fixed.
        void setDomain(const Vec3& minimumBoundary, const Vec3& maximumBoundary);
        /// Selects periodic axes before the first successful initialization or checkpoint restore.
        void setPeriodicAxes(bool periodicX, bool periodicY, bool periodicZ);
        /// Sets the positive integration interval [s].
        void setTimeStep(Real timeStep);
        /// Sets the extra search distance for sphere-sphere Verlet neighbors [m].
        /// Pass zero to use the direct search on every step.
        void setSphereSphereVerletSkin(Real particleVerletSkin);
        /// Sets the sphere-to-level-set candidate buffer [m]. Zero selects a fresh grid search each step.
        void setSphereLevelSetVerletSkin(Real particleVerletSkin);
        /// Overrides automatic LevelSetParticle Verlet skins. Pass two zeros to disable caching.
        /// @param particleVerletSkin Conservative extra distance for particle-pair searches [m].
        /// @param surfaceNodeVerletSkin Conservative extra distance for surface-node searches [m].
        /// A positive surface-node skin requires a positive particle skin.
        void setLevelSetParticleVerletSkin(Real particleVerletSkin, Real surfaceNodeVerletSkin);
        /// Sets the world-space gravity acceleration [m/s²].
        void setGravity(const Vec3& gravity);
        /// The first call to initialize() locks the output settings permanently.
        /// Sets the directory for animation frames and the final fast-start file.
        void setOutputDirectory(const std::string& directory);
        /// Sets the positive step interval for scheduled animation frames.
        void setAnimationOutputIntervalSteps(std::size_t intervalSteps);
        /// Replaces the list of extra stored animation fields. An empty list selects the default fields.
        void setAnimationOutputFields(const AnimationOutputFields& extraFields);

        /// Returns the execution mode selected during configuration.
        DEMExecutionMode executionMode() const noexcept
        {
            return executionMode_;
        }

        /// Returns the minimum world-space bounds of the search domain [m].
        const Vec3& minimumBoundary() const noexcept
        {
            return minimumBoundary_;
        }
        /// Returns the maximum world-space bounds of the search domain [m].
        const Vec3& maximumBoundary() const noexcept
        {
            return maximumBoundary_;
        }
        /// Returns the configured world-space gravity acceleration [m/s²].
        const Vec3& gravity() const noexcept
        {
            return gravity_;
        }
        /// Returns the configured time step [s].
        Real timeStep() const noexcept
        {
            return timeStep_;
        }

        /// Advances one velocity-Verlet step from the initialized model.
        /// Starts with particle loads already evaluated for the current step.
        /// An integration failure leaves the tables unusable. Subsequent steps and finalization rethrow it.
        virtual void step();

        /// Returns the elapsed simulation time [s].
        Real time() const noexcept
        {
            return time_;
        }
        /// Returns the current step index, starting at zero.
        std::size_t stepIndex() const noexcept
        {
            return stepIndex_;
        }
        /// Returns the configured stopping step.
        std::size_t totalSteps() const noexcept
        {
            return totalSteps_;
        }
        /// Borrows the configured directory for animation and the final fast-start file.
        const std::string& outputDirectory() const noexcept
        {
            return outputDirectory_;
        }
        /// Returns the interval between animation frames in completed steps.
        std::size_t animationOutputIntervalSteps() const noexcept
        {
            return animationOutputIntervalSteps_;
        }

        /// Prescribes host particle motion before contact search at evaluationStep.
        virtual void applyPrescribedMotionCpu(
            const DEMParticleMotionHost<Sphere>& sphereMotion,
            const DEMParticleMotionHost<LevelSetParticle>& levelSetParticleMotion,
            std::size_t evaluationStep);

        /// Applies external loads to both host particle populations in CPU mode.
        virtual void applyExternalLoadsCpu(
            const DEMParticleStatesHost<Sphere>& sphereStates,
            const DEMParticleStatesHost<LevelSetParticle>& levelSetParticleStates,
            const SphereRelatedInteractionStorage& sphereSphereInteractions,
            const SphereRelatedInteractionStorage& sphereLevelSetInteractions,
            const LevelSetInteractionStorage& levelSetLevelSetInteractions,
            std::size_t evaluationStep);

        /// Adds coupling loads to host particles after external loads.
        /// The sphere view is empty in Hybrid mode.
        virtual void applyCouplingCpu(
            const DEMParticleStatesHost<Sphere>& sphereStates,
            const DEMParticleStatesHost<LevelSetParticle>& levelSetParticleStates);

#if FUNDEMGAMMA_HAS_CUDA
        /// Advances to an absolute step without finalizing. A host request returns control after a complete step.
        virtual void advanceGpuSteps(std::size_t targetStepIndex, const std::function<bool()>& shouldYield = {});

        /// Records endpoint constraints and observations after the final velocity update in continuous GPU mode.
        virtual void applyStepEndpointGpu(const std::size_t*, cudaStream_t) {}

        /// Prescribes motion before contact search.
        /// Enqueue kernels on stream and read *evaluationStepDevice inside the kernels during replay.
        virtual void applyPrescribedMotionGpu(
            const DEMParticleMotionDevice<SphereStorage>& sphereMotion,
            const DEMParticleMotionDevice<LevelSetParticleStorage>& levelSetParticleMotion,
            const std::size_t* evaluationStepDevice,
            cudaStream_t stream);

        /// Prescribes device sphere and host level-set motion before contact search in Hybrid mode.
        /// The default implementation invokes the corresponding CPU and GPU hooks.
        virtual void applyPrescribedMotionHybrid(
            const DEMParticleMotionDevice<SphereStorage>& sphereMotion,
            const DEMParticleMotionHost<LevelSetParticle>& levelSetParticleMotion,
            std::size_t evaluationStep,
            cudaStream_t stream);

        /// Applies external loads after contact and bond assembly.
        /// Enqueue kernels on stream and read *evaluationStepDevice inside the kernels during replay.
        virtual void applyExternalLoadsGpu(
            const DEMParticleStatesDevice<SphereStorage>& sphereStates,
            const DEMParticleStatesDevice<LevelSetParticleStorage>& levelSetParticleStates,
            const SphereRelatedInteractionStorage& sphereSphereInteractions,
            const SphereRelatedInteractionStorage& sphereLevelSetInteractions,
            const LevelSetInteractionStorage& levelSetLevelSetInteractions,
            const std::size_t* evaluationStepDevice,
            cudaStream_t stream);

        /// Applies external loads to device spheres on the stream and to host level-set particles in Hybrid mode.
        /// Reads level-set–level-set interactions through a host-only view.
        /// The default implementation calls the CPU and GPU callbacks with their respective particle views.
        virtual void applyExternalLoadsHybrid(
            const DEMParticleStatesDevice<SphereStorage>& sphereStates,
            const DEMParticleStatesHost<LevelSetParticle>& levelSetParticleStates,
            const SphereRelatedInteractionStorage& sphereSphereInteractions,
            const SphereRelatedInteractionStorage& sphereLevelSetInteractions,
            const LevelSetInteractionStorage::ConstHostView& levelSetLevelSetInteractions,
            std::size_t evaluationStep,
            cudaStream_t stream);

        /// Adds coupling loads to device particles on the supplied stream after external loads.
        /// The level-set view is empty in Hybrid mode.
        virtual void applyCouplingGpu(
            const DEMParticleStatesDevice<SphereStorage>& sphereStates,
            const DEMParticleStatesDevice<LevelSetParticleStorage>& levelSetParticleStates,
            cudaStream_t stream);
#endif

        /// Returns the fast-start extension kind, or an empty view for a standalone DEM solver.
        virtual std::string_view fastStartExtensionKind() const noexcept;
        /// Reads a derived solver extension after the base model has passed file validation.
        virtual void readFastStartExtension(const FastStartFile& file, const FastStartData& DEMData);
        /// Writes the derived solver extension into the same unpublished checkpoint.
        virtual void writeFastStartExtension(const FastStartFile& file) const;
        /// Writes the current frame. Automatic intermediate frames defer the scene index until run completion.
        void writeAnimationFrame(bool refreshScene = true);

    private:
#if FUNDEMGAMMA_HAS_CUDA
        /// Downloads the rows needed for scheduled animation output.
        void download(cudaStream_t stream);
#endif

        /// Publishes the completed fast-start file and the final animation scene.
        void writeFinalOutput();

        /// Requires a model open to additions and changes between runs.
        void requireConfigurable() const;
        /// Rejects changes to settings locked by the first initialization.
        void requireBeforeInitialization() const;

        /// Sets the automatic Verlet distances and checks the reach of distinct periodic pairs.
        void initializeContactSearchDistances();
        /// Validates the positive finite period of each enabled axis before building the grids.
        void validatePeriodicDomainLengths() const;
        /// Selects automatic skins from the current LevelSetParticle sizes and query grids after grid construction.
        void initializeLevelSetParticleVerletSkin(
            Real levelSetLevelSetPairReach, Real minimumParticleDiameter, Real minimumSdfGridSpacing);

        /// Evaluates the current particle loads at the start of a run without advancing the springs.
        void initializeParticleLoads();

        /// Applies prescribed motion, captures history and searches current host contacts.
        void prepareParticleInteractionsCpu();
#if FUNDEMGAMMA_HAS_CUDA
        /// Applies prescribed motion, captures history and searches current device contacts.
        void prepareParticleInteractionsGpu(cudaStream_t stream);
        /// Prepares the host node search and completes both sphere-related searches on the GPU.
        void prepareParticleInteractionsHybrid(cudaStream_t stream);
        /// Captures the preceding spring state once, before the first search attempt.
        void captureContactHistoryGpu(cudaStream_t stream);
        /// Reserves the initial or requested capacities and invalidates any recorded device addresses.
        void prepareCudaSolverGraph(cudaStream_t stream);
        /// Records grid mapping, candidate and contact passes on the current graph capture stream.
        void launchContactSearchPassesGpu(cudaStream_t stream);
        /// Enqueues a search or capacity retry without replaying motion or contact history.
        void launchContactSearchGpu(cudaStream_t stream);
        /// Collects pending growth requests and repeats only the search after resizing.
        void finishContactSearchGpu(cudaStream_t stream);
#endif

        /// Assembles host contact and bond forces before applying external and coupled loads.
        void updateParticleLoadsCpu(Real historyTimeStep);
#if FUNDEMGAMMA_HAS_CUDA
        /// Assembles the current device contacts and bonds before applying external and coupled loads.
        void updateParticleLoadsGpu(Real historyTimeStep, cudaStream_t stream);
        /// Combines device sphere-related loads with the host level-set search and assembly.
        void updateParticleLoadsHybrid(Real historyTimeStep, cudaStream_t stream);
#endif

        /// Advances host linear and angular velocities by half a time step.
        void launchIntegrateVelocitiesCpu();
#if FUNDEMGAMMA_HAS_CUDA
        /// Advances device linear and angular velocities by half a time step.
        void launchIntegrateVelocitiesGpu(cudaStream_t stream);
        /// Advances sphere velocities on the GPU and level-set velocities on the CPU by half a time step.
        void launchIntegrateVelocitiesHybrid(cudaStream_t stream);
#endif

        /// Advances host positions and orientations by one time step.
        void launchIntegratePosesCpu();
#if FUNDEMGAMMA_HAS_CUDA
        /// Advances device positions and orientations by one time step.
        void launchIntegratePosesGpu(cudaStream_t stream);
        /// Advances sphere poses on the GPU and level-set poses on the CPU by one time step.
        void launchIntegratePosesHybrid(cudaStream_t stream);
#endif

        SphereStorage spheres_;
        LevelSetParticleStorage levelSetParticles_;
        SpatialGridStorage sphereSpatialGrid_;
        SpatialGridStorage levelSetParticleSpatialGrid_;
        SphereRelatedInteractionStorage sphereSphereInteractions_;
        SphereRelatedVerletStorage sphereSphereVerletNeighbors_;
        SphereRelatedInteractionStorage sphereLevelSetInteractions_;
        SphereRelatedVerletStorage sphereLevelSetVerletNeighbors_;
        LevelSetInteractionStorage levelSetLevelSetInteractions_;

        GeometryStorage geometries_;
        ParticleMaterialStorage particleMaterials_;
        LinearContactMaterialStorage linearContactMaterials_;
        LevelSetContactMaterialStorage levelSetContactMaterials_;
        BondMaterialStorage bondMaterials_;

        Vec3 minimumBoundary_{0, 0, 0};
        Vec3 maximumBoundary_{0, 0, 1};
        FixedArray<bool, 3> periodicAxes_{}; ///< Axes using periodic images in the configured domain.
        Vec3 gravity_{0, 0, -9.81}; ///< World acceleration used by the velocity integrator [m/s²].
        Real timeStep_{1.e-6};
        Real sphereSphereVerletSkin_{0}; ///< Extra sphere-pair search distance [m].
        Real sphereLevelSetVerletSkin_{0}; ///< Extra sphere-to-level-set search distance [m].
        Real levelSetParticleVerletSkin_{0}; ///< Extra particle-pair search distance [m].
        Real surfaceNodeVerletSkin_{0}; ///< Extra surface-node search distance [m].
        bool hasExplicitLevelSetParticleVerletSkin_{false}; ///< A configured pair of values overrides automatic sizing.

#if FUNDEMGAMMA_HAS_CUDA
        std::unique_ptr<CudaSolverGraph> cudaSolverGraph_; ///< Recorded operations for contact search and time stepping.
#endif

        // Recomputed at initialization. A batch with no possible contact may still have bonds.
        bool hasEligibleSphereSpherePairs_{false}; ///< At least two spheres, including a mobile one.
        bool hasEligibleSphereLevelSetPairs_{false}; ///< Both particle types present with at least one mobile body.
        bool hasEligibleLevelSetLevelSetPairs_{false}; ///< At least two level sets, including a mobile one.

        std::size_t totalSteps_{0};
        std::size_t animationOutputIntervalSteps_{1'000'000};
        std::string outputDirectory_{"output"};
        AnimationOutputFields animationOutputFields_{};
        DEMExecutionMode executionMode_{DEMExecutionMode::Cpu}; ///< Mode selected during configuration.

        std::exception_ptr stepFailure_{}; ///< Prevents advancing or publishing a partially integrated step.
        bool hasInitialized_{false}; ///< Tracks successful model preparation and locks settings during initialization.
        std::size_t stepIndex_{0};
        Real time_{0};
        std::filesystem::path fastStartInputPath_; ///< Explicitly loaded checkpoint to protect during output cleanup.
        std::filesystem::path fastStartInputExtensionPath_; ///< Companion of the selected input checkpoint.
        DEMSolverState state_{DEMSolverState::Configurating};
    };
} // namespace fundem
