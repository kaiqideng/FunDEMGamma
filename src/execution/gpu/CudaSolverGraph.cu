/// @file CudaSolverGraph.cu
#include "CudaSolverGraph.h"

#include "data/CudaStatus.h"

#include <cuda/atomic>

#include <algorithm>
#include <array>
#include <chrono>
#include <new>
#include <stdexcept>
#include <thread>

namespace fundem
{
    namespace
    {
        constexpr unsigned k_capacityCheckThreads = 128;

        /// Enumerates the owned graph handles for upload and cleanup, including partial construction.
        auto executablePhases(const StepSchedule& schedule) noexcept
        {
            std::array<cudaGraphExec_t, 4 + static_cast<int>(Rebuild::Count)> phases{
                schedule.motionAndHistory_, schedule.loadsAndVelocity_, schedule.verletCheck_, schedule.contactSearch_};
            std::copy_n(schedule.rebuilds_, static_cast<int>(Rebuild::Count), phases.begin() + 4);
            return phases;
        }

        /// Allocate one complete list after its scan. Rebuilding one end never relocates the other.
        /// Tail launch ordering serializes the two writers, including when both lists expire together.
        __device__ bool reserveNeighborRows(
            StepSchedule* schedule,
            StepProgress* progress,
            SearchTable table,
            std::size_t rowCount)
        {
            const bool spherePairs = table == SearchTable::SphereNeighbors;
            const auto otherRows = spherePairs ? schedule->mixedNeighborRows_ : schedule->sphereNeighborRows_;
            const auto otherTable = spherePairs ? SearchTable::MixedNeighbors : SearchTable::SphereNeighbors;
            auto& otherRequest = progress->requiredRows_[static_cast<int>(otherTable)];
            if (otherRequest != 0 || rowCount > schedule->neighborPoolRows_ - otherRows)
            {
                // Size a single retry for the current lengths at both ends of the pool.
                if (otherRequest == 0)
                {
                    otherRequest = static_cast<int>(otherRows);
                }
                return false;
            }
            if (spherePairs)
            {
                schedule->sphereNeighborRows_ = rowCount;
                schedule->sphereSlaveIndices_ = schedule->neighborPool_;
            }
            else
            {
                schedule->mixedNeighborRows_ = rowCount;
                schedule->mixedSlaveIndices_ = schedule->neighborPool_ + (schedule->neighborPoolRows_ - rowCount);
            }
            return true;
        }

        /// One block reads the last end offset and clears all owner counts only if the table cannot be filled.
        /// Dependent passes then see empty intervals until the host retries with larger buffers.
        __global__ void checkSearchCapacityKernel(
            int* ownerCounts,
            StepProgress* progress,
            StepSchedule* schedule,
            const int* endOffsets,
            std::size_t ownerCount,
            std::size_t rowCapacity,
            SearchTable table)
        {
            __shared__ bool canFill;
            if (threadIdx.x == 0)
            {
                const int totalRows = endOffsets[ownerCount - 1];
                if (table == SearchTable::SphereContacts || table == SearchTable::MixedContacts ||
                    table == SearchTable::NodeContacts)
                {
                    // A standalone search has exactly one contact table. Include its total in the progress copy.
                    progress->contactCount_ = totalRows;
                }
                const bool pooled = schedule->neighborPool_ &&
                    (table == SearchTable::SphereNeighbors || table == SearchTable::MixedNeighbors);
                canFill = totalRows >= 0 && (pooled
                    ? reserveNeighborRows(schedule, progress, table, static_cast<std::size_t>(totalRows))
                    : static_cast<std::size_t>(totalRows) <= rowCapacity);
                if (!canFill)
                {
                    progress->requiredRows_[static_cast<int>(table)] = totalRows;
                }
            }
            __syncthreads();
            if (canFill)
            {
                return;
            }
            for (std::size_t ownerIndex = threadIdx.x; ownerIndex < ownerCount; ownerIndex += blockDim.x)
            {
                ownerCounts[ownerIndex] = 0;
            }
        }

        /// Ends a failed capture before releasing its stream.
        void abandonCapture(cudaStream_t stream)
        {
            cudaGraph_t discardedGraph{};
            if (cudaStreamEndCapture(stream, &discardedGraph) == cudaSuccess && discardedGraph)
            {
                cudaGraphDestroy(discardedGraph);
            }
        }

        /// Only the dispatcher writes the launch status. A rejected launch stops the chain.
        __device__ void launchPhase(StepProgress* progress, cudaGraphExec_t phase)
        {
            if (progress->launchStatus_ == cudaSuccess)
            {
                progress->launchStatus_ = cudaGraphLaunch(phase, cudaStreamGraphTailLaunch);
            }
        }

        /// Begin at the displacement check when caching is enabled, otherwise run the direct search.
        __global__ void dispatchSearchKernel(StepProgress* progress, const StepSchedule* schedule)
        {
            launchPhase(progress, schedule->verletCheck_ ? schedule->verletCheck_ : schedule->contactSearch_);
        }

        /// Tail launches run in enqueue order. The grid, candidate lists and exact search may share scratch.
        __global__ void dispatchRebuildsAndContactsKernel(StepProgress* progress, StepSchedule* schedule)
        {
            // Both scans need the space of discarded lists. Keep a cached list intact at its own end.
            if (schedule->rebuildRequired_[static_cast<int>(Rebuild::SpherePairs)])
            {
                schedule->sphereNeighborRows_ = 0;
            }
            if (schedule->rebuildRequired_[static_cast<int>(Rebuild::MixedPairs)])
            {
                schedule->mixedNeighborRows_ = 0;
            }
            for (int layer = 0; layer < static_cast<int>(Rebuild::Count); ++layer)
            {
                if (schedule->rebuilds_[layer] && schedule->rebuildRequired_[layer])
                {
                    launchPhase(progress, schedule->rebuilds_[layer]);
                }
            }
            launchPhase(progress, schedule->contactSearch_);
        }

        /// A failed scan must stop before forces, damage or a second velocity update can be applied.
        __global__ void dispatchLoadsKernel(StepProgress* progress, const StepSchedule* schedule)
        {
            // A manual step reuses the recorded search but integrates its own loads and velocity.
            if (progress->targetStepIndex_ == 0 || !schedule->loadsAndVelocity_)
            {
                return;
            }
            for (const int requiredRows : progress->requiredRows_)
            {
                if (requiredRows != 0)
                {
                    return;
                }
            }
            launchPhase(progress, schedule->loadsAndVelocity_);
        }

        using YieldSignal = cuda::atomic_ref<int, cuda::thread_scope_system>;

        /// Commit the clock only after a full step, then let the GPU start the next evaluation.
        __global__ void completeStepKernel(StepProgress* progress, const StepSchedule* schedule, Real timeStep)
        {
            progress->completedTime_ += timeStep;
            if (progress->evaluationStepIndex_ < progress->targetStepIndex_ &&
                (!progress->yieldSignal_ || YieldSignal(*progress->yieldSignal_).load(cuda::memory_order_relaxed) == 0))
            {
                ++progress->evaluationStepIndex_;
                launchPhase(progress, schedule->motionAndHistory_);
            }
        }
    } // namespace

    void CudaSolverGraph::uploadEvaluationStep(std::size_t evaluationStep, cudaStream_t stream)
    {
        if (!schedule_.contactSearch_)
        {
            // The first motion kernel reads the clock before the first search graph is uploaded.
            throwOnCudaError(cudaEventRecord(searchFinished_, allocationStream_));
            throwOnCudaError(cudaStreamWaitEvent(stream, searchFinished_, 0));
        }
        *progressHost_ = {};
        progressHost_->evaluationStepIndex_ = evaluationStep;
        throwOnCudaError(cudaMemcpyAsync(
            progressDevice_, progressHost_, sizeof(StepProgress), cudaMemcpyHostToDevice, stream));
    }

    void CudaSolverGraph::launchSearch(const StreamRecorder& recordSearch, cudaStream_t stream)
    {
        if (!schedule_.contactSearch_)
        {
            captureSearch(recordSearch);
            upload(stream);
        }
        const auto searchEntry = schedule_.verletCheck_ ? schedule_.verletCheck_ : schedule_.contactSearch_;
        throwOnCudaError(cudaGraphLaunch(searchEntry, stream));
        if (capacityGuaranteed_ && !schedule_.verletCheck_)
        {
            // No tail dispatch or request is possible. The next operation on stream consumes the result.
            throwOnCudaError(cudaEventRecord(searchFinished_, stream));
            return;
        }
        downloadProgress(stream);
    }

    bool CudaSolverGraph::finishSearch(cudaStream_t stream)
    {
        if (capacityGuaranteed_ && !schedule_.verletCheck_)
        {
            return true;
        }
        throwOnCudaError(cudaStreamSynchronize(stream));
        return hasCapacity();
    }

    bool CudaSolverGraph::launchBatch(
        std::size_t& completedStepIndex,
        Real& completedTime,
        const StreamRecorder& recordMotionAndHistory,
        const StreamRecorder& recordSearch,
        const StreamRecorder& recordLoadsAndVelocity,
        std::size_t targetStepIndex,
        Real timeStep,
        bool resumeSearch,
        const std::function<bool()>& shouldYield,
        cudaStream_t stream)
    {
        if (!schedule_.motionAndHistory_)
        {
            schedule_.motionAndHistory_ = capture([&](cudaStream_t motionStream)
            {
                recordMotionAndHistory(motionStream);
                dispatchSearchKernel<<<1, 1, 0, motionStream>>>(progressDevice_, scheduleDevice_);
                throwOnCudaError(cudaGetLastError());
            });
            const bool reuseSearch = schedule_.contactSearch_ != nullptr;
            if (!reuseSearch)
            {
                captureSearch(recordSearch);
            }
            schedule_.loadsAndVelocity_ = capture([&](cudaStream_t loadStream)
            {
                recordLoadsAndVelocity(loadStream);
                completeStepKernel<<<1, 1, 0, loadStream>>>(progressDevice_, scheduleDevice_, timeStep);
                throwOnCudaError(cudaGetLastError());
            });
            if (reuseSearch)
            {
                // Attach only the new handles. The device owns the live candidate metadata.
                throwOnCudaError(cudaMemcpyAsync(
                    scheduleDevice_, &schedule_, offsetof(StepSchedule, verletCheck_), cudaMemcpyHostToDevice, stream));
                throwOnCudaError(cudaGraphUpload(schedule_.motionAndHistory_, stream));
                throwOnCudaError(cudaGraphUpload(schedule_.loadsAndVelocity_, stream));
            }
            else
            {
                upload(stream);
            }
        }

        *progressHost_ = {};
        progressHost_->evaluationStepIndex_ = completedStepIndex + 1;
        progressHost_->targetStepIndex_ = targetStepIndex;
        progressHost_->completedTime_ = completedTime;
        if (shouldYield)
        {
            // A second kernel can be queued behind the entire device launch chain on some drivers.
            // Only interruptible runs read this mapped word. The normal solver uses device memory alone.
            if (!yieldSignalHost_)
            {
                throwOnCudaError(cudaHostAlloc(&yieldSignalHost_, sizeof(int), cudaHostAllocMapped));
                new (yieldSignalHost_) int{};
            }
            YieldSignal(*yieldSignalHost_).store(0, cuda::memory_order_relaxed);
            throwOnCudaError(cudaHostGetDevicePointer(&progressHost_->yieldSignal_, yieldSignalHost_, 0));
        }
        throwOnCudaError(cudaMemcpyAsync(
            progressDevice_, progressHost_, sizeof(StepProgress), cudaMemcpyHostToDevice, stream));

        const auto searchEntry = schedule_.verletCheck_ ? schedule_.verletCheck_ : schedule_.contactSearch_;
        throwOnCudaError(cudaGraphLaunch(resumeSearch ? searchEntry : schedule_.motionAndHistory_, stream));
        if (shouldYield)
        {
            const auto spinUntil = std::chrono::steady_clock::now() + std::chrono::microseconds(100);
            while (true)
            {
                const auto status = cudaStreamQuery(stream);
                if (status != cudaErrorNotReady)
                {
                    throwOnCudaError(status);
                    break;
                }
                if (shouldYield())
                {
                    YieldSignal(*yieldSignalHost_).store(1, cuda::memory_order_relaxed);
                    break;
                }
                if (std::chrono::steady_clock::now() < spinUntil)
                {
                    std::this_thread::yield();
                }
                else
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
        }
        downloadProgress(stream);
        throwOnCudaError(cudaStreamSynchronize(stream));
        completedTime = progressHost_->completedTime_;
        completedStepIndex = progressHost_->evaluationStepIndex_ - 1;
        if (!hasCapacity())
        {
            return false;
        }
        completedStepIndex = progressHost_->evaluationStepIndex_;
        return true;
    }

    void CudaSolverGraph::launchScan(
        NeighborRangeStorage& ranges,
        SearchTable table,
        std::size_t rowCapacity,
        cudaStream_t stream)
    {
        const auto endOffsets = ranges.device<NeighborRange::EndOffsetField>();
        if (endOffsets.size_ == 0)
        {
            return;
        }

        std::size_t workspaceBytes{};
        void* workspace = scanWorkspace(workspaceBytes);
        NeighborRange::launchComputePrefixSumOnDevice(ranges, workspace, workspaceBytes, stream);

        const bool pooled = schedule_.neighborPool_ &&
            (table == SearchTable::SphereNeighbors || table == SearchTable::MixedNeighbors);
        if (!capacityGuaranteed_ || pooled)
        {
            checkSearchCapacityKernel<<<1, k_capacityCheckThreads, 0, stream>>>(
                ranges.device<NeighborRange::CountField>().data_, progressDevice_, scheduleDevice_,
                endOffsets.data_, endOffsets.size_, rowCapacity, table);
            throwOnCudaError(cudaGetLastError());
        }
    }

    void CudaSolverGraph::recordRebuild(const StreamRecorder& record, Rebuild layer, cudaStream_t stream)
    {
        if (!schedule_.verletCheck_)
        {
            record(stream);
            return;
        }
        schedule_.rebuilds_[static_cast<int>(layer)] = capture(record);
    }

    void CudaSolverGraph::reserveScan(NeighborRangeStorage& ranges, cudaStream_t stream)
    {
        std::size_t workspaceBytes{};
        NeighborRange::launchComputePrefixSumOnDevice(ranges, nullptr, workspaceBytes, stream);
        reserveScratch(workspaceBytes, 0);
    }

    CudaSolverGraph::CudaSolverGraph(bool capacityGuaranteed, std::size_t neighborPoolRows)
        : capacityGuaranteed_(capacityGuaranteed)
    {
        throwOnCudaError(cudaStreamCreateWithFlags(&allocationStream_, cudaStreamNonBlocking));
        try
        {
            throwOnCudaError(cudaMallocHost(&progressHost_, sizeof(StepProgress)));
            new (progressHost_) StepProgress{};
            throwOnCudaError(cudaEventCreateWithFlags(&searchFinished_, cudaEventDisableTiming));
            if (neighborPoolRows != 0)
            {
                schedule_.neighborPool_ = static_cast<int*>(allocate(neighborPoolRows * sizeof(int)));
                schedule_.neighborPoolRows_ = neighborPoolRows;
            }
            progressDevice_ = static_cast<StepProgress*>(allocate(sizeof(StepProgress)));
            scheduleDevice_ = static_cast<StepSchedule*>(allocate(sizeof(StepSchedule)));
            throwOnCudaError(cudaMemsetAsync(progressDevice_, 0, sizeof(StepProgress), allocationStream_));
        }
        catch (...)
        {
            release();
            throw;
        }
    }

    CudaSolverGraph::~CudaSolverGraph()
    {
        release();
    }

    void CudaSolverGraph::recordVerletCheck(const StreamRecorder& record)
    {
        schedule_.verletCheck_ = capture([&](cudaStream_t checkStream)
        {
            record(checkStream);
            dispatchRebuildsAndContactsKernel<<<1, 1, 0, checkStream>>>(progressDevice_, scheduleDevice_);
            throwOnCudaError(cudaGetLastError());
        });
    }

    const std::size_t* CudaSolverGraph::evaluationStepDevice() const noexcept
    {
        return &progressDevice_->evaluationStepIndex_;
    }

    int CudaSolverGraph::contactCount() const noexcept
    {
        return progressHost_->contactCount_;
    }

    const StepProgress& CudaSolverGraph::progress() const noexcept
    {
        return *progressHost_;
    }

    std::size_t CudaSolverGraph::neighborPoolRows() const noexcept
    {
        return schedule_.neighborPoolRows_;
    }

    int CudaSolverGraph::requiredRows(SearchTable table) const noexcept
    {
        return progressHost_->requiredRows_[static_cast<int>(table)];
    }

    int* CudaSolverGraph::request(SearchTable table) const noexcept
    {
        return progressDevice_->requiredRows_ + static_cast<int>(table);
    }

    int* const* CudaSolverGraph::slaveParticleIndices(SearchTable table, int* persistentIndices) noexcept
    {
        if (table == SearchTable::SphereNeighbors)
        {
            schedule_.sphereSlaveIndices_ = persistentIndices;
            return &scheduleDevice_->sphereSlaveIndices_;
        }
        schedule_.mixedSlaveIndices_ = persistentIndices;
        return &scheduleDevice_->mixedSlaveIndices_;
    }

    bool* CudaSolverGraph::rebuildRequired() const noexcept
    {
        return scheduleDevice_->rebuildRequired_;
    }

    int* CudaSolverGraph::firstSearch() const noexcept
    {
        return &scheduleDevice_->firstSearch_;
    }

    void CudaSolverGraph::reserveScratch(std::size_t workspaceBytes, std::size_t hitBytes)
    {
        scanWorkspaceBytes_ = std::max(scanWorkspaceBytes_, workspaceBytes);
        contactCacheBytes_ = std::max(contactCacheBytes_, hitBytes);
    }

    void* CudaSolverGraph::scanWorkspace(std::size_t& workspaceBytes)
    {
        if (!scanWorkspace_)
        {
            // A standalone displacement check has no scan plan and requests its own minimum.
            scanWorkspaceBytes_ = std::max(scanWorkspaceBytes_, workspaceBytes);
            if (scanWorkspaceBytes_ == 0)
            {
                throw std::logic_error("Reserve the GPU search workspace before recording a scan.");
            }
            scanWorkspace_ = allocate(scanWorkspaceBytes_);
        }
        if (workspaceBytes > scanWorkspaceBytes_)
        {
            throw std::logic_error("The recorded scan exceeds the planned GPU search workspace.");
        }
        workspaceBytes = scanWorkspaceBytes_;
        return scanWorkspace_;
    }

    void* CudaSolverGraph::contactCache(std::size_t bytes)
    {
        if (!bytes)
        {
            return nullptr;
        }
        if (!contactCache_)
        {
            contactCacheBytes_ = std::max(contactCacheBytes_, bytes);
            contactCache_ = allocate(contactCacheBytes_, true);
        }
        return bytes <= contactCacheBytes_ ? contactCache_ : nullptr;
    }

    void CudaSolverGraph::upload(cudaStream_t stream)
    {
        throwOnCudaError(cudaMemcpyAsync(
            scheduleDevice_, &schedule_, sizeof(StepSchedule), cudaMemcpyHostToDevice, allocationStream_));
        throwOnCudaError(cudaEventRecord(searchFinished_, allocationStream_));
        throwOnCudaError(cudaStreamWaitEvent(stream, searchFinished_, 0));
        for (const auto executable : executablePhases(schedule_))
        {
            if (executable)
            {
                throwOnCudaError(cudaGraphUpload(executable, stream));
            }
        }
    }

    void CudaSolverGraph::downloadProgress(cudaStream_t stream)
    {
        throwOnCudaError(cudaMemcpyAsync(
            progressHost_, progressDevice_, sizeof(StepProgress), cudaMemcpyDeviceToHost, stream));
    }

    cudaGraphExec_t CudaSolverGraph::capture(const StreamRecorder& record)
    {
        // Separate nonblocking streams allow a layer to be recorded while recording the exact search.
        cudaStream_t captureStream{};
        throwOnCudaError(cudaStreamCreateWithFlags(&captureStream, cudaStreamNonBlocking));
        cudaGraph_t capturedGraph{};
        try
        {
            throwOnCudaError(cudaStreamBeginCapture(captureStream, cudaStreamCaptureModeRelaxed));
            record(captureStream);
            throwOnCudaError(cudaStreamEndCapture(captureStream, &capturedGraph));
        }
        catch (...)
        {
            abandonCapture(captureStream);
            cudaStreamDestroy(captureStream);
            throw;
        }
        cudaStreamDestroy(captureStream);

        cudaGraphExec_t executable{};
        const auto status = cudaGraphInstantiate(&executable, capturedGraph, cudaGraphInstantiateFlagDeviceLaunch);
        cudaGraphDestroy(capturedGraph);
        throwOnCudaError(status);
        return executable;
    }

    void CudaSolverGraph::captureSearch(const StreamRecorder& recordSearch)
    {
        schedule_.contactSearch_ = capture([&](cudaStream_t searchStream)
        {
            recordSearch(searchStream);
            // The load successor is attached only when run() extends this search to complete steps.
            dispatchLoadsKernel<<<1, 1, 0, searchStream>>>(progressDevice_, scheduleDevice_);
            throwOnCudaError(cudaGetLastError());
        });
    }

    void CudaSolverGraph::release() noexcept
    {
        if (searchFinished_)
        {
            cudaStreamWaitEvent(allocationStream_, searchFinished_, 0);
            cudaEventDestroy(searchFinished_);
        }
        for (const auto executable : executablePhases(schedule_))
        {
            if (executable)
            {
                cudaGraphExecDestroy(executable);
            }
        }
        for (auto* allocation : {scanWorkspace_, contactCache_, static_cast<void*>(schedule_.neighborPool_),
                                 static_cast<void*>(progressDevice_), static_cast<void*>(scheduleDevice_)})
        {
            if (allocation)
            {
                cudaFreeAsync(allocation, allocationStream_);
            }
        }
        cudaStreamDestroy(allocationStream_);
        if (yieldSignalHost_)
        {
            cudaFreeHost(yieldSignalHost_);
        }
        if (progressHost_)
        {
            cudaFreeHost(progressHost_);
        }
    }

    void* CudaSolverGraph::allocate(std::size_t bytes, bool optional)
    {
        void* allocation = nullptr;
        const auto allocationStatus = cudaMallocAsync(&allocation, bytes, allocationStream_);
        if (allocationStatus != cudaSuccess)
        {
            if (optional && allocationStatus == cudaErrorMemoryAllocation)
            {
                const auto error = cudaGetLastError();
                if (error != cudaErrorMemoryAllocation)
                {
                    throwOnCudaError(error);
                }
                return nullptr;
            }
            throwOnCudaError(allocationStatus);
        }
        return allocation;
    }

    bool CudaSolverGraph::hasCapacity() const
    {
        // The caller has committed the last completed clock before propagating a launch failure.
        throwOnCudaError(progressHost_->launchStatus_);
        bool allTablesFit = true;
        for (const int requiredRows : progressHost_->requiredRows_)
        {
            if (requiredRows < 0)
            {
                throw std::range_error("The device search range exceeds the supported index range.");
            }
            if (requiredRows > 0)
            {
                allTablesFit = false;
            }
        }
        return allTablesFit;
    }
} // namespace fundem
