/// @file SPHBackend.h
#pragma once

#include "sph/SPHFastStartData.h"
#include "sph/SPHTypes.h"

#include <memory>
#include <optional>
#include <vector>

namespace fundem
{
    /// Owns the pinned native CPU SPH system and the last fully accepted coupling result.
    class SPHBackend
    {
    public:
        SPHBackend();
        ~SPHBackend();

        SPHBackend(const SPHBackend&) = delete;
        SPHBackend& operator=(const SPHBackend&) = delete;

        /// Imports one fluid body and the fixed layout of its wall samples.
        /// A zero CPU thread count uses the native host concurrency.
        void initialize(const FluidConfig& config,
                        const std::vector<FluidParticleInput>& fluid,
                        const std::vector<WallSample>& walls,
                        const std::vector<WallMotion>& initialWallMotions,
                        const Vec3& gravity,
                        Real timeOrigin,
                        int cpuThreadCount = 0,
                        const std::vector<FluidJet>& jets = {});

        bool isInitialized() const noexcept;

        /// Prepares a full native acoustic step using wall motion sampled at its start [s].
        Real prepareAcousticStep(const std::vector<WallMotion>& walls);

        /// Returns the duration of the pending step [s], if there is one.
        std::optional<Real> preparedAcousticTimeStep() const noexcept;

        /// Accepts the prepared step when its full duration fits within the DEM endpoint [s].
        void advancePreparedStep(Real DEMEndpointTime);

        /// Returns the last accepted acoustic endpoint [s].
        Real acceptedTime() const;

        /// Borrows the latest reactions indexed by wall owner.
        const std::vector<WallLoad>& wallLoads() const;

        /// Borrows the last accepted observations, collecting particle fields once on first access.
        /// Use wallLoads() and acceptedTime() to avoid collecting the fluid particles during coupling.
        const SPHCouplingResult& result() const;

        /// Captures healthy native state, including any prepared acoustic step.
        void captureFastStart(SPHBackendFastStartData& data) const;

        /// Validates checkpoint data without creating or modifying a native system.
        static void validateFastStart(const SPHBackendFastStartData& data);

        /// Restores a native checkpoint on a fresh backend without advancing its clocks.
        void restoreFastStart(const SPHBackendFastStartData& data, int cpuThreadCount);

    private:
        friend class SPHDEMSolver;

        /// Evaluates the native acoustic stability limit without changing the accepted fluid state.
        Real acousticTimeStep() const;

        /// Advances at most one acoustic step, stopping at the indicated DEM endpoint.
        /// A prepared step from a legacy checkpoint is completed without repeating its setup.
        Real advanceCouplingStep(const std::vector<WallMotion>& walls, Real DEMEndpointTime,
                                 Real acousticLimit, Real demTimeStep);

        /// Replaces the last substep reaction with the equivalent load of the whole DEM interval.
        void publishCouplingLoads(std::vector<WallLoad>& loads);

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace fundem
