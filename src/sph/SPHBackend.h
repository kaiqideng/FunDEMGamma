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
                        int cpuThreadCount = 0);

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

        /// Borrows the last accepted observations.
        const SPHCouplingResult& result() const;

        /// Captures healthy native state, including any prepared acoustic step.
        void captureFastStart(SPHBackendFastStartData& data) const;

        /// Validates checkpoint data without creating or modifying a native system.
        static void validateFastStart(const SPHBackendFastStartData& data);

        /// Restores a native checkpoint on a fresh backend without advancing its clocks.
        void restoreFastStart(const SPHBackendFastStartData& data, int cpuThreadCount);

    private:
        friend class SPHDEMSolver;

        /// Prepares an acoustic step for the healthy coupled solver with no pending step.
        /// @param walls World kinematics at the acoustic start, one row per configured wall owner.
        void prepareAcousticStepForCoupling(const std::vector<WallMotion>& walls);

        /// Tests a prepared acoustic step against an already validated DEM endpoint and accepts it if it fits.
        /// The coupled solver must supply an initialized, healthy backend with a prepared step.
        /// @param DEMEndpointTime Finite nondecreasing DEM endpoint [s].
        /// @return The accepted acoustic time [s], or no value if the full step is still pending.
        std::optional<Real> advancePreparedStepIfReady(Real DEMEndpointTime);

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace fundem
