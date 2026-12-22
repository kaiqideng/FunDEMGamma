/// @file SPHDEMSolver.h
#pragma once

#include "solver/DEMSolver.h"
#include "sph/SPHBackend.h"
#include "sph/SPHTypes.h"
#include "sph/output/SPHFastStart.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace fundem
{
    /// Couples native LevelSet walls to a single SPHinXsys fluid body.
    class SPHDEMSolver : public DEMSolver
    {
    public:
        /// Validates the coupling model before the native solver evaluates its first loads.
        void initialize() override;

        /// Runs native DEM scheduling and publishes a scene from the completed fluid and rigid frames.
        void run() override;

        /// Borrows the last accepted result until the next successful fluid publication.
        const SPHCouplingResult& result() const;

    protected:
        using DEMSolver::add;
        using DEMSolver::setExecutionGpu;

        /// Uses the same requested host thread count for DEM and SPHinXsys.
        void setExecutionCpu(int cpuThreadCount);

        /// Read the latest owner reactions without downloading the fluid particle columns.
        const std::vector<WallLoad>& wallLoads() const
        {
            return backend_.wallLoads();
        }

        /// Configures the fluid domain, default material and reference speed before the first solve.
        void setFluidConfig(const FluidConfig& config);

        /// Appends a fluid input and returns its stable original row index.
        std::size_t add(const FluidParticleInput& particle);

        /// Adds a finite circular inlet. Its returned index identifies every particle from this jet.
        std::size_t add(const FluidJet& jet);

        /// Sets the common wall sample spacing and the world-coordinate lattice cell corner [m].
        void setWallSampling(const Vec3& latticeOrigin, Real spacing);

        /// Binds a native level-set particle and returns its wall owner index.
        /// @param levelSetRow Index in the native particle table.
        /// @param prescribedMotion Set for prescribed motion even if the infinite-mass wall starts at rest.
        std::size_t bindLevelSetWall(std::size_t levelSetRow, bool prescribedMotion = false);

        /// Sets native gravity before the fluid backend captures it [m/s²].
        void setGravity(const Vec3& worldGravity);

        /// Selects whether the run records sampled fluid reaction loads on each completed DEM step.
        /// @param enabled Whether to write the wall-load CSV.
        void setWallLoadOutputEnabled(bool enabled);

        /// Advances one native interval and marks a partially advanced coupling as failed on exception.
        void step() override;

    private:
        using DEMSolver::setExecutionHybrid;

        /// Identifies the SPH extension in a fast-start archive.
        std::string_view fastStartExtensionKind() const noexcept override;

        /// Stages and validates the SPH checkpoint before the base solver commits its DEM model.
        void readFastStartExtension(const FastStartFile& file, const FastStartData& DEMData) override;

        /// Writes the accepted native SPH state and the coupling history at the final DEM endpoint.
        void writeFastStartExtension(const FastStartFile& file) const override;

        /// Restores a staged native state without evaluating any forces.
        void restoreCoupling();

        void requireHealthyCoupling() const;
        void requireConfigurableCoupling() const;
        void validateWallBindings() const;

        /// Advances the fluid and adds wall reactions to the native level-set particle loads.
        void applyCouplingCpu(
            const DEMParticleStatesHost<Sphere>&,
            const DEMParticleStatesHost<LevelSetParticle>& states) final;

#if FUNDEMGAMMA_SPH_HAS_GPU
        /// Advances the fluid and adds the latest reactions to the device loads on the DEM stream.
        void applyCouplingGpu(
            const DEMParticleStatesDevice<SphereStorage>&,
            const DEMParticleStatesDevice<LevelSetParticleStorage>& states,
            cudaStream_t stream) final;
#endif

        /// Starts the fluid clock from the first captured wall poses without advancing it.
        void initializeCoupling(Real timeOrigin);

        /// Returns the elapsed exchange interval [s], or zero while waiting for a complete DEM step.
        Real couplingIntervalDuration(Real DEMTime);

        /// Computes mean wall velocities and accelerations over the whole coupling window.
        /// @param states Native host particle kinematics ordered by DEM row.
        /// @param duration Elapsed DEM time since the preceding wall capture [s].
        void captureWallInterval(const DEMParticleStatesHost<LevelSetParticle>& states, Real duration);

        /// Samples the wall motions used to prepare an acoustic step.
        /// @param fraction Position of the substep start within the coupling window.
        /// @return Sampled poses and interval-averaged kinematics in wall owner order.
        std::vector<WallMotion> sampleWallMotion(Real fraction) const;

        /// Integrates up to the DEM endpoint and combines the substep reactions about one center.
        /// @param DEMTime Validated finite, nondecreasing DEM endpoint [s].
        /// @param duration Positive duration of the coupling window [s].
        void advanceFluidTo(Real DEMTime, Real duration);
        void addWallLoadsCpu(const DEMParticleStatesHost<LevelSetParticle>& states) const;

        /// Writes scheduled fluid and diagnostic data using the last accepted result.
        /// On an output error, finalizes the completed native interval before propagating the error.
        void writeRunOutput();

        std::optional<FluidConfig> fluidConfig_;
        std::vector<FluidParticleInput> fluidInputs_;
        std::vector<FluidJet> jets_; ///< Inlets staged for the first initialization.
        std::optional<Real> wallSpacing_;
        Vec3 wallLatticeOrigin_{};
        std::vector<SPHFastStartBinding> wallBindings_;
        std::vector<WallMotion> previousWallMotions_;
        std::vector<WallMotion> currentWallMotions_;
        std::optional<Real> previousDEMTime_;
        Real acousticLimit_{}; ///< Native stability estimate cached while DEM advances to the next exchange [s].
        SPHBackend backend_;
        std::optional<SPHFastStartData> stagedFastStart_; ///< Validated rows awaiting native initialization.
        int cpuThreadCount_{}; ///< Zero selects the native host concurrency.
        bool couplingFailed_{false}; ///< A failed integration may have left DEM or SPH partially advanced.
        bool runActive_{false}; ///< Enables scheduling when the native run loop is active.
        bool wallLoadOutputEnabled_{false}; ///< Records sampled reaction loads by DEM step.
    };
} // namespace fundem
