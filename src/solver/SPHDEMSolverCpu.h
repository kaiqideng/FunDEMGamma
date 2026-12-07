/// @file SPHDEMSolverCpu.h
#pragma once

#include "execution/cpu/SPHWallBoundaryCpu.h"
#include "math/Constants.h"
#include "math/Vec3.h"
#include "particle/storage/SPHWallParticleStorage.h"
#include "particle/types/LevelSetParticle.h"
#include "solver/DEMSolver.h"
#include "solver/SPHSolverCpu.h"

#include <cstddef>
#include <vector>

namespace fundem
{
    /// Runs CPU SPH and native DEM on the same clock through DEM's external-load evaluations.
    /// Owns the boundary samples, their motion, and the latest hydrodynamic loads by level-set row.
    class SPHDEMSolverCpu : public DEMSolver
    {
    public:
        /// Borrows a configurable fluid that must outlive the coupled solver.
        /// @param fluid CPU fluid with its initial particle rows.
        explicit SPHDEMSolverCpu(SPHSolverCpu& fluid) noexcept;

        /// Detaches the wall before releasing its storage. The fluid retains its completed state.
        ~SPHDEMSolverCpu() override;

        /// Prepares the wall and both solvers, including the initial hydrodynamic load.
        /// Requires at least one scheduled DEM step.
        void initialize();

        /// Advances one scheduled DEM step, substepping the fluid to the new load evaluation time.
        void step();

        /// Advances manual steps to a scheduled time on the fixed DEM step grid.
        /// @param targetTime Absolute simulation time [s].
        void advanceTo(Real targetTime);

        /// Finalizes an initialized native DEM run and retains the completed fluid and load records.
        void finalize();

        /// Runs the configured schedule through native DEM, including its configured output.
        void run();

        using DEMSolver::stepIndex;
        using DEMSolver::time;

        /// Borrows the completed host rigid bodies in their native level-set row order.
        const LevelSetParticleStorage& bodies() const noexcept;

        /// Borrows the latest fluid forces on the native level-set rows [N].
        const std::vector<Vec3>& levelSetForces() const noexcept;

        /// Borrows the latest fluid torques about the corresponding centers of mass [N·m].
        const std::vector<Vec3>& levelSetTorques() const noexcept;

    protected:
        /// Sets the world bounds for both solvers.
        /// @param minimum Lower world-coordinate bounds [m].
        /// @param maximum Upper world-coordinate bounds [m].
        void setDomain(const Vec3& minimum, const Vec3& maximum);

        /// Sets the gravity used by both integrators and by the moving-wall pressure equation.
        /// @param gravity World-coordinate acceleration [m/s²].
        void setGravity(const Vec3& gravity);

        /// Sets the fixed native DEM integration interval.
        /// @param timeStep Positive interval [s].
        void setTimeStep(Real timeStep);

        /// Sets the sampling spacing of all level-set walls. The default is the minimum fluid spacing.
        /// @param spacing Positive wall sampling spacing [m].
        void setWallSamplingSpacing(Real spacing);

        /// Accepts only nonperiodic domains in the coupled solver.
        /// @param periodicX Whether to enable periodic images along X.
        /// @param periodicY Whether to enable periodic images along Y.
        /// @param periodicZ Whether to enable periodic images along Z.
        void setPeriodicAxes(bool periodicX, bool periodicY, bool periodicZ);

    private:
        using DEMSolver::setExecutionGpu;
        using DEMSolver::setExecutionHybrid;

        /// Tracks the coupled lifecycle separately from the native solver's configuration state.
        enum class CouplingState
        {
            Configuring,
            Stepping,
            Finalized,
            Interrupted
        };

        /// Holds one owner's native drift start and the endpoint after any prescribed motion.
        class BodyMotionInterval
        {
        public:
            LevelSetParticle driftStart;    ///< Completed body after the native first half kick.
            SPHWallBodyMotion endpoint;     ///< Observed world pose and velocities at the load evaluation.
            bool prescribed{false};         ///< Whether prescribed motion changed the native drift endpoint.
        };

        /// Checks that the fluid and wall settings can still be changed.
        void requireConfiguration() const;

        /// Builds the wall topology and attaches it before the first native load evaluation.
        void prepareCoupling();

        /// Replays the native rigid drift and supplies wall kinematics at each fluid substep.
        /// @param endpointTime New native DEM load evaluation time [s].
        void advanceFluidToEndpoint(Real endpointTime);

        /// Records observed endpoints and identifies owners whose motion overrides the native drift.
        void prepareBodyMotionIntervals();

        /// Publishes each owner's native drift or interpolated prescribed motion.
        /// @param timeFraction Fraction of the native DEM interval elapsed.
        /// @param intervalTime Time between the published native DEM clocks [s].
        void updateDriftMotions(Real timeFraction, Real intervalTime);

        /// Publishes the observed native endpoint poses, with acceleration estimated from the preceding fluid load.
        /// @param intervalTime Time between the native endpoint clocks, or zero for the initial load [s].
        void updateEndpointMotions(Real intervalTime);

        /// Adds fluid loads to the bound level-set rows and saves the completed rigid state for the next drift.
        /// @param[in,out] levelSetStates Native rows carrying the dry loads and endpoint kinematics.
        void applyWallLoads(const DEMHostParticleStates<LevelSetParticle>& levelSetStates);

        /// Advances the fluid to the native load evaluation time and adds its physical endpoint reaction.
        /// @param sphereStates Native spherical rows, which are outside the fluid boundary model.
        /// @param[in,out] levelSetStates Native level-set rows with writable forces and torques.
        /// @param sphereSphereInteractions Native sphere–sphere interaction batch.
        /// @param sphereLevelSetInteractions Native sphere–level-set interaction batch.
        /// @param levelSetLevelSetInteractions Native level-set–level-set interaction batch.
        /// @param evaluationStep Native step associated with the load evaluation.
        void applyExternalLoadsCpu(
            const DEMHostParticleStates<Sphere>& sphereStates,
            const DEMHostParticleStates<LevelSetParticle>& levelSetStates,
            const SphereRelatedInteractionStorage& sphereSphereInteractions,
            const SphereRelatedInteractionStorage& sphereLevelSetInteractions,
            const LevelSetInteractionStorage& levelSetLevelSetInteractions,
            std::size_t evaluationStep) final;

        SPHSolverCpu& fluid_;                               ///< Borrowed CPU fluid advanced by the load callback.
        SPHWallParticleStorage wallParticles_;                ///< Owned wall quadrature with native owner indices.
        SPHWallBoundaryCpu wallBoundary_;                     ///< Boundary operations borrowing the wall particles.
        std::vector<SPHWallBodyMotion> bodyMotions_;            ///< World motion per native level-set row.
        std::vector<LevelSetParticle> completedBodies_;       ///< Post-kick states to use at the next interval start.
        std::vector<BodyMotionInterval> bodyMotionIntervals_; ///< Native and prescribed motion over the current step.
        std::vector<Vec3> levelSetForces_;                     ///< Hydrodynamic force by native owner row [N].
        std::vector<Vec3> levelSetTorques_;                    ///< Hydrodynamic torque about each owner center [N·m].
        Vec3 gravity_{0, 0, -9.81};                            ///< Common world gravity [m/s²].
        Real timeStep_{1.e-6};                                ///< Configured native DEM interval [s].
        Real wallSamplingSpacing_{};                          ///< Wall sample spacing, or zero for automatic [m].
        Real completedTime_{};                                ///< Last completed rigid load evaluation time [s].
        CouplingState couplingState_{CouplingState::Configuring}; ///< Coupling lifecycle state.
        bool hasInitialLoad_{false};                          ///< Whether the native initial load is available.
    };
} // namespace fundem
