/// @file SPHBackend.h
#pragma once

#include "sph/SPHFastStartData.h"
#include "sph/SPHTypes.h"

#include <memory>
#include <optional>
#include <vector>

namespace fundem
{
    struct SPHFastStartBinding;
    struct SPHFastStartData;

    /// Owns the pinned native SPH system and the last fully accepted coupling result.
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

        /// Construct the CPU backend after the public reader or the coupled solver validated all checkpoint rows.
        void restoreValidatedFastStartCpu(const SPHBackendFastStartData& data, int cpuThreadCount);

#if FUNDEMGAMMA_SPH_HAS_GPU
        /// Reports whether the retained native state belongs to the device backend.
        bool isGpu() const noexcept;

        /// Checks the native SYCL queue against the CUDA context selected by DEM.
        static void validateGpuDevice();

        /// Creates the device operators and binds wall owners to their native DEM rows.
        void initializeGpu(const FluidConfig& config,
                           const std::vector<FluidParticleInput>& fluid,
                           const std::vector<WallSample>& walls,
                           const std::vector<WallMotion>& initialWallMotions,
                           const Vec3& gravity,
                           const std::vector<SPHFastStartBinding>& bindings,
                           const std::vector<FluidJet>& jets,
                           Real timeOrigin);

        /// Restore the native fields, open advection window and last accepted wall interval on the GPU.
        void restoreFastStartGpu(const SPHFastStartData& data);

        /// Borrows the last accepted reactions in wall binding order.
        const WallLoad* deviceWallLoads() const;

        /// Borrows the map from each fixed or moving wall to its DEM row.
        const SPHFastStartBinding* deviceWallBindings() const;

        /// Capture one complete interval from CUDA poses and reduce the maximum wall speed.
        void launchCaptureWallInterval(const Vec3* positions, const Quaternion* orientations, Real duration);

        /// Copy the last accepted wall motion when a host checkpoint is requested.
        void downloadWallMotions(std::vector<WallMotion>& motions) const;
#endif

        /// Evaluates the native acoustic stability limit without changing the accepted fluid state.
        Real acousticTimeStep() const;

        /// Advances at most one acoustic step, stopping at the indicated DEM endpoint.
        /// A prepared step from a legacy checkpoint is completed without repeating its setup.
        Real advanceCouplingStep(const std::vector<WallMotion>& walls, Real DEMEndpointTime,
                                 Real acousticLimit, Real demTimeStep, Real exchangeStartTime);

        /// Replaces the last substep reaction with the equivalent load of the whole DEM interval.
        void publishCouplingLoads(std::vector<WallLoad>& loads);

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace fundem
