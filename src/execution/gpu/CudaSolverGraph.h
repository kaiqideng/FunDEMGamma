/// @file CudaSolverGraph.h
#pragma once

#include "interaction/storage/NeighborRangeStorage.h"
#include "math/Constants.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <functional>

namespace fundem
{
    /// Device dispatch order. Both spatial grids precede the candidate lists that read them.
    enum class Rebuild
    {
        SphereSpatialGridCellMapping,
        LevelSetParticleSpatialGridCellMapping,
        SpherePairs,
        MixedPairs,
        LevelSetPairs,
        SurfaceNodes,
        Count
    };

    /// Slots report insufficient storage only. Effective lengths remain in the scanned ranges.
    enum class SearchTable
    {
        SphereNeighbors,
        MixedNeighbors,
        LevelSetNeighbors,
        ActiveNodes,
        NodeNeighbors,
        SphereContacts,
        MixedContacts,
        NodeContacts,
        Count
    };

    /// One transfer reports the last evaluation and any table that needs more device rows.
    class StepProgress
    {
    public:
        std::size_t evaluationStepIndex_{0}; ///< Step being evaluated, including a step interrupted by a full table.
        std::size_t targetStepIndex_{0}; ///< Last step requested by the solver.
        cudaError_t launchStatus_{cudaSuccess}; ///< First rejected device launch, if any.
        int contactCount_{0}; ///< Last contact scan total for independent queries.
        Real completedTime_{0}; ///< Time after the last completed velocity update [s].
        int* yieldSignal_{nullptr}; ///< Mapped host signal for interruptible runs only.
        int requiredRows_[static_cast<int>(SearchTable::Count)]{}; ///< Zero on success, negative on scan overflow.
    };

    /// Device launch order. Each cached layer owns one executable and a GPU decision flag.
    class StepSchedule
    {
    public:
        cudaGraphExec_t motionAndHistory_{}; ///< First half-step, prescribed motion and previous springs.
        cudaGraphExec_t loadsAndVelocity_{}; ///< Force assembly, second half-step and clock update.
        cudaGraphExec_t verletCheck_{}; ///< Displacement reduction and selection of required rebuilds.
        cudaGraphExec_t rebuilds_[static_cast<int>(Rebuild::Count)]{}; ///< Spatial grids before candidate lists.
        cudaGraphExec_t contactSearch_{}; ///< Exact contact counts, scans and fills.
        bool rebuildRequired_[static_cast<int>(Rebuild::Count)]{}; ///< Direct layers stay enabled.
        int* neighborPool_{nullptr}; ///< Shared arena for the two sphere-related Verlet lists.
        std::size_t neighborPoolRows_{}; ///< Total index slots available across both lists.
        std::size_t sphereNeighborRows_{}; ///< Active prefix owned by sphere pairs.
        std::size_t mixedNeighborRows_{}; ///< Active suffix owned by sphere to level-set pairs.
        int* sphereSlaveIndices_{nullptr}; ///< First row of the current sphere list.
        int* mixedSlaveIndices_{nullptr}; ///< First row of the current mixed list.
        int firstSearch_{1}; ///< The first evaluation populates every enabled cache.
    };

    /// Records work on a stream dedicated to one device-launchable graph.
    using StreamRecorder = std::function<void(cudaStream_t)>;

    /// Manages CUDA Graph capture, replay and scratch memory for solver operations.
    /// Standalone searches record contact generation. Full steps also record motion and load assembly.
    class CudaSolverGraph
    {
    public:
        // CUDA stream operations
        /// Publishes the host step for initialization or explicit stepping before either GPU callback.
        void uploadEvaluationStep(std::size_t evaluationStep, cudaStream_t stream);

        /// Enqueues a search and its progress transfer so the host can prepare independent work.
        void launchSearch(const StreamRecorder& recordSearch, cudaStream_t stream);
        /// Waits for the search report. Returns false when the caller must grow tables and retry.
        bool finishSearch(cudaStream_t stream);

        /// Runs until the target step or the first search that needs more rows.
        /// @param[in,out] completedStepIndex Last complete step, excluding any interrupted step.
        /// @param[in,out] completedTime Time at the last complete step [s].
        /// @param recordMotionAndHistory Records the first velocity update, motion and history capture.
        /// @param recordSearch Records candidate and contact generation.
        /// @param recordLoadsAndVelocity Records the loads and final velocity update.
        /// @param targetStepIndex Absolute step at which to stop.
        /// @param timeStep Integration interval [s].
        /// @param resumeSearch Skip motion and history capture on the interrupted step after growth.
        /// @param shouldYield Optional nonblocking host check for pause, cancellation or pending model commands.
        /// @param stream Orders replay and the final progress transfer to the host.
        /// @return True at a complete step, false if the solver must grow the reported tables and retry.
        bool launchBatch(
            std::size_t& completedStepIndex,
            Real& completedTime,
            const StreamRecorder& recordMotionAndHistory,
            const StreamRecorder& recordSearch,
            const StreamRecorder& recordLoadsAndVelocity,
            std::size_t targetStepIndex,
            Real timeStep,
            bool resumeSearch,
            const std::function<bool()>& shouldYield,
            cudaStream_t stream);

        /// Scans owner counts on stream and prevents an oversized fill without reading the total on the host.
        /// @param[in,out] ranges Device counts and inclusive end offsets for the destination table.
        /// @param table Destination whose growth request is recorded on failure.
        /// @param rowCapacity Number of rows available in the destination.
        /// @param stream Orders the scan and capacity check before the fill.
        void launchScan(NeighborRangeStorage& ranges, SearchTable table, std::size_t rowCapacity, cudaStream_t stream);

        /// Records a rebuild on stream, unconditionally when the layer has no Verlet cache.
        void recordRebuild(const StreamRecorder& record, Rebuild layer, cudaStream_t stream);

        /// Includes this scan in the shared scratch requirement before capture.
        void reserveScan(NeighborRangeStorage& ranges, cudaStream_t stream);

        // Operations without a stream
        /// Reserves a common index pool for solver Verlet lists. Standalone queries keep their storage.
        explicit CudaSolverGraph(bool capacityGuaranteed, std::size_t neighborPoolRows = 0);
        /// Releases the executable before freeing its captured addresses.
        ~CudaSolverGraph();
        /// A graph exclusively owns its executable and allocations.
        CudaSolverGraph(const CudaSolverGraph&) = delete;
        /// Prevents sharing captured addresses through copy assignment.
        CudaSolverGraph& operator=(const CudaSolverGraph&) = delete;

        /// Records the displacement check that selects which cached layers to refresh.
        void recordVerletCheck(const StreamRecorder& record);

        /// Borrows the step index read by motion and load kernels on the solver stream.
        const std::size_t* evaluationStepDevice() const noexcept;

        /// Returns the count from a completed standalone query.
        int contactCount() const noexcept;
        /// Reads all growth requests before releasing storage bound to the old graph.
        const StepProgress& progress() const noexcept;
        /// Keeps reserved index space when a different table forces a new recording.
        std::size_t neighborPoolRows() const noexcept;
        /// Returns the number of rows requested for a standalone search.
        int requiredRows(SearchTable table) const noexcept;

        /// Borrows the device slot that receives the required row count when a table is too small.
        int* request(SearchTable table) const noexcept;

        /// Returns a device slot shared by the candidate writer and the exact contact reader.
        /// Standalone queries bind their persistent storage so the list survives graph destruction.
        int* const* slaveParticleIndices(SearchTable table, int* persistentIndices) noexcept;

        /// Borrows the device rebuild decisions in Rebuild order.
        bool* rebuildRequired() const noexcept;

        /// Borrows the device flag cleared by the first Verlet displacement check.
        int* firstSearch() const noexcept;

        /// Combines scratch requirements of sequential phases without allocating during sizing.
        void reserveScratch(std::size_t workspaceBytes, std::size_t hitBytes);
        /// Borrows scratch space shared by sequential reductions, selections and prefix scans.
        /// @param[in,out] workspaceBytes Minimum bytes for a reduction, or zero for a pre-sized CUB operation.
        /// Receives a local copy of the available bytes so CUB cannot modify the graph's reservation.
        void* scanWorkspace(std::size_t& workspaceBytes);

        /// Borrows hit data across count, scan and fill. Returns nullptr when caching is unavailable.
        void* contactCache(std::size_t bytes);

    private:
        // CUDA stream operations
        /// Publishes an initial schedule and uploads each recorded phase before its first launch.
        void upload(cudaStream_t stream);

        /// Enqueues one pinned report after the graph and its device-launched successors.
        void downloadProgress(cudaStream_t stream);

        // Operations without a stream
        /// Records one immutable phase, including any final tail launches.
        cudaGraphExec_t capture(const StreamRecorder& record);

        /// Records contact production and the transition to force assembly for a complete step.
        void captureSearch(const StreamRecorder& recordSearch);

        /// Releases partial construction and completed graphs in stream order.
        void release() noexcept;

        /// Allocates one graph-owned buffer. Only the optional contact cache may return nullptr.
        void* allocate(std::size_t bytes, bool optional = false);

        /// Returns false if a table must grow. Throws if the prefix sum exceeded the supported index range.
        bool hasCapacity() const;

        cudaEvent_t searchFinished_{}; ///< Orders the first replay and pending scratch reads before release.
        StepSchedule schedule_{}; ///< Owns the phase handles until all launches complete.
        StepSchedule* scheduleDevice_{nullptr}; ///< GPU copy used for tail launches.
        bool capacityGuaranteed_{false}; ///< All possible pairs fit in the reserved rows.

        int* yieldSignalHost_{nullptr}; ///< Pinned word independent of asynchronous progress transfers.
        StepProgress* progressHost_{nullptr}; ///< Pinned progress record read by the solver.
        StepProgress* progressDevice_{nullptr}; ///< Device clock and per-table growth requests.
        cudaStream_t allocationStream_{}; ///< Allocates scratch outside stream capture.
        void* scanWorkspace_{nullptr}; ///< Reused by non-overlapping device operations.
        std::size_t scanWorkspaceBytes_{0}; ///< Current workspace capacity in bytes.
        void* contactCache_{nullptr}; ///< Optional hit data reused by consecutive contact searches.
        std::size_t contactCacheBytes_{0}; ///< Current hit cache capacity in bytes.
    };
} // namespace fundem
