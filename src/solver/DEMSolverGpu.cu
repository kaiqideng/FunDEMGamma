/// @file DEMSolverGpu.cu
#include "DEMSolver.h"

#include "data/CudaStatus.h"
#include "execution/gpu/contactSearchKernel.h"
#include "execution/gpu/interactionForceAssemblyKernel.h"
#include "execution/gpu/motionIntegrationKernel.h"
#include "execution/gpu/updateParticleSpatialGridCellMappingKernel.h"
#include "execution/sharedCore/periodicBoundary.h"

#include <algorithm>
#include <climits>
#include <exception>

namespace fundem
{
    void DEMSolver::prepareParticleInteractionsGpu(cudaStream_t stream)
    {
        cudaSolverGraph_->uploadEvaluationStep(stepIndex_, stream);
        applyPrescribedMotionGpu(
            DEMParticleMotionDevice<SphereStorage>::fromStorage(spheres_),
            DEMParticleMotionDevice<LevelSetParticleStorage>::fromStorage(levelSetParticles_),
            cudaSolverGraph_->evaluationStepDevice(), stream);
        captureContactHistoryGpu(stream);
        launchContactSearchGpu(stream);
        finishContactSearchGpu(stream);
    }

    void DEMSolver::prepareCudaSolverGraph(cudaStream_t stream)
    {
        const bool searchNodeContacts = executionMode_ == DEMExecutionMode::Gpu && hasEligibleLevelSetLevelSetPairs_;
        const std::size_t sphereCount = spheres_.size();
        const std::size_t levelSetCount = levelSetParticles_.size();
        const std::size_t nodeCount = levelSetLevelSetInteractions_.globalSurfaceNodes().size();
        // Fixed particles form the last spatial grid level and can only pair with mobile particles.
        const auto fixedParticleCount = [](const SpatialGridStorage& spatialGrid) -> std::size_t
        {
            const int lastSpatialGridLevelIndex = spatialGrid.gridLevelCount() - 1;
            return spatialGrid.gridLevel(lastSpatialGridLevelIndex).isFixedParticleGridLevel_
                ? spatialGrid.particleCount(lastSpatialGridLevelIndex) : 0;
        };
        const auto unorderedPairCount = [](std::size_t count)
        {
            return count > 1 ? count * (count - 1) / 2 : 0;
        };
        const auto fixedSphereCount = fixedParticleCount(sphereSpatialGrid_);
        const auto fixedLevelSetCount = fixedParticleCount(levelSetParticleSpatialGrid_);
        const auto maxSpherePairs = unorderedPairCount(sphereCount) - unorderedPairCount(fixedSphereCount);
        const auto maxMixedPairs = sphereCount * levelSetCount - fixedSphereCount * fixedLevelSetCount;
        const auto maxLevelSetPairs = unorderedPairCount(levelSetCount) - unorderedPairCount(fixedLevelSetCount);

        // Only mobile level-set masters query surface nodes. Global indices still include fixed bodies.
        std::size_t mobileNodeCount = nodeCount;
        if (searchNodeContacts && fixedLevelSetCount != 0)
        {
            const auto& nodeOffsets = levelSetLevelSetInteractions_.globalSurfaceNodeOffsetsByLevelSetParticle();
            for (std::size_t particleIndex = 0; particleIndex < levelSetCount; ++particleIndex)
            {
                if (levelSetParticles_.host(particleIndex).inverseMass() == 0)
                {
                    mobileNodeCount -= nodeOffsets[particleIndex + 1] - nodeOffsets[particleIndex];
                }
            }
        }
        const auto maxNodePairs = searchNodeContacts ? mobileNodeCount * (levelSetCount - 1) : 0;
        // Small tables fit every possible pair and need no overflow check at fill time.
        constexpr std::size_t k_minimumSpareRows = 8192;
        // An interrupted graph has finished on the caller stream. Retain only its requests and pool size.
        const auto previousPoolRows = cudaSolverGraph_ ? cudaSolverGraph_->neighborPoolRows() : 0;
        const auto progress = cudaSolverGraph_ ? cudaSolverGraph_->progress() : StepProgress{};
        cudaSolverGraph_.reset();
        std::size_t neighborPoolRows = 0;
        const bool capacityGuaranteed =
            (!hasEligibleSphereSpherePairs_ || maxSpherePairs <= k_minimumSpareRows) &&
            (!hasEligibleSphereLevelSetPairs_ || maxMixedPairs <= k_minimumSpareRows) &&
            (!searchNodeContacts ||
                (maxLevelSetPairs <= k_minimumSpareRows && maxNodePairs <= k_minimumSpareRows));

        // Exact contacts and history expose stable column addresses to recorded user kernels.
        // Owner scans allocate the live prefix. Spare rows absorb peaks without moving those addresses.
        const auto targetRows = [&](SearchTable table, std::size_t estimate, std::size_t upperBound)
        {
            const std::size_t required = progress.requiredRows_[static_cast<int>(table)];
            if (required > upperBound)
            {
                throw std::logic_error("A search table exceeds the number of distinct owner and slave pairs.");
            }
            constexpr std::size_t k_maximumInitialSpareRows = 65536;
            const auto expectedRows = std::max(required, estimate);
            const auto spareRows = std::clamp(expectedRows / 2, k_minimumSpareRows, k_maximumInitialSpareRows);
            return std::min({std::max(required + required / 2, expectedRows + spareRows),
                             upperBound, static_cast<std::size_t>(INT_MAX)});
        };
        const auto reserveContacts = [&](auto& interactions, std::size_t rows)
        {
            interactions.contacts().ensureRowsDevice(rows, stream);
            interactions.contactHistories().ensureRowsDevice(interactions.contacts().deviceRowCount(), stream);
        };
        if (hasEligibleSphereSpherePairs_)
        {
            reserveContacts(sphereSphereInteractions_,
                targetRows(SearchTable::SphereContacts, sphereCount, maxSpherePairs));
            if (sphereSphereVerletSkin_ > 0)
            {
                neighborPoolRows += targetRows(SearchTable::SphereNeighbors, sphereCount * 4, maxSpherePairs);
            }
        }
        if (hasEligibleSphereLevelSetPairs_)
        {
            reserveContacts(sphereLevelSetInteractions_,
                targetRows(SearchTable::MixedContacts, sphereCount / 16, maxMixedPairs));
            if (sphereLevelSetVerletSkin_ > 0)
            {
                neighborPoolRows += targetRows(SearchTable::MixedNeighbors, sphereCount, maxMixedPairs);
            }
        }
        if (searchNodeContacts)
        {
            auto& interactions = levelSetLevelSetInteractions_;
            // A new graph must record both rebuilds even if the previous executable left valid candidates.
            interactions.invalidateParticleNeighborCache();
            reserveContacts(interactions, targetRows(SearchTable::NodeContacts, levelSetCount, maxNodePairs));
            interactions.particleNeighbors().ensureRowsDevice(
                targetRows(SearchTable::LevelSetNeighbors, levelSetCount * 4, maxLevelSetPairs), stream);
            if (levelSetParticleVerletSkin_ > 0)
            {
                interactions.particleNeighborReferencePoses().resizeRowsDevice(levelSetCount, stream);
            }
            if (surfaceNodeVerletSkin_ > 0)
            {
                auto& candidates = interactions.surfaceNodeNeighbors();
                candidates.activeNodeCount().ensureRowsDevice(1, stream);
                const auto activeRows = targetRows(SearchTable::ActiveNodes, levelSetCount, mobileNodeCount);
                candidates.activeGlobalSurfaceNodeIndices().ensureRowsDevice(activeRows, stream);
                const auto activeCapacity = std::min(
                    mobileNodeCount, candidates.activeGlobalSurfaceNodeIndices().deviceRowCount());
                candidates.activeGlobalSurfaceNodeIndices().resizeRowsDevice(activeCapacity, stream);
                candidates.nodeNeighborRanges().resizeRowsDevice(activeCapacity, stream);
                // Every active node has at least one candidate and can touch more than one surface.
                candidates.particleNeighborRowIndices().ensureRowsDevice(
                    targetRows(SearchTable::NodeNeighbors, activeCapacity, maxNodePairs), stream);
                interactions.surfaceNodeNeighborReferencePoses().resizeRowsDevice(levelSetCount, stream);
                interactions.activeNodeContactBlockRanges().resizeRowsDevice(
                    candidates.contactScanBlockCount(nodeCount), stream);
            }
        }
        cudaSolverGraph_ = std::make_unique<CudaSolverGraph>(
            capacityGuaranteed, std::max(previousPoolRows, neighborPoolRows));

        // Captured pointers cannot move. Plan both reusable buffers across the enabled searches first.
        if (hasEligibleSphereSpherePairs_)
        {
            reserveSphereSearchScratch(
                *cudaSolverGraph_, sphereSphereInteractions_, 0, sphereSphereVerletSkin_ > 0, stream);
        }
        if (hasEligibleSphereLevelSetPairs_)
        {
            reserveSphereSearchScratch(
                *cudaSolverGraph_, sphereLevelSetInteractions_, levelSetCount, sphereLevelSetVerletSkin_ > 0, stream);
        }
        if (searchNodeContacts)
        {
            reserveLevelSetSearchScratch(
                *cudaSolverGraph_, levelSetLevelSetInteractions_, surfaceNodeVerletSkin_ > 0, stream);
        }
    }

    void DEMSolver::launchContactSearchPassesGpu(cudaStream_t stream)
    {
        const bool searchNodeContacts = executionMode_ == DEMExecutionMode::Gpu && hasEligibleLevelSetLevelSetPairs_;
        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        auto& cudaSolverGraph = *cudaSolverGraph_;
        const bool needsDirectLevelSetSpatialGridCellMapping =
            (hasEligibleSphereLevelSetPairs_ && sphereLevelSetVerletSkin_ == 0) ||
            (searchNodeContacts && levelSetParticleVerletSkin_ == 0);
        launchCheckContactVerletNeighbors(
            cudaSolverGraph, sphereSphereVerletNeighbors_, sphereLevelSetVerletNeighbors_, levelSetLevelSetInteractions_,
            spheres_, levelSetParticles_, geometries_,
            hasEligibleSphereSpherePairs_ ? sphereSphereVerletSkin_ : 0,
            hasEligibleSphereLevelSetPairs_ ? sphereLevelSetVerletSkin_ : 0,
            searchNodeContacts ? levelSetParticleVerletSkin_ : 0,
            searchNodeContacts ? surfaceNodeVerletSkin_ : 0,
            needsDirectLevelSetSpatialGridCellMapping);

        const auto launchUpdateSphereSpatialGridCellMapping = [&](cudaStream_t mappingStream)
        {
            launchUpdateParticleSpatialGridCellMapping(
                sphereSpatialGrid_, spheres_, domainLength, periodicAxes_, mappingStream);
        };
        const auto launchUpdateLevelSetParticleSpatialGridCellMapping = [&](cudaStream_t mappingStream)
        {
            launchUpdateParticleSpatialGridCellMapping(
                levelSetParticleSpatialGrid_, levelSetParticles_, domainLength, periodicAxes_, mappingStream);
        };
        if (hasEligibleSphereSpherePairs_)
        {
            cudaSolverGraph.recordRebuild(launchUpdateSphereSpatialGridCellMapping, Rebuild::SphereSpatialGridCellMapping, stream);
            launchSearchSphereSphereContacts(
                cudaSolverGraph, sphereSphereInteractions_, sphereSphereVerletNeighbors_, spheres_, sphereSpatialGrid_,
                domainLength, periodicAxes_, sphereSphereVerletSkin_, stream);
        }
        if (hasEligibleSphereLevelSetPairs_ || searchNodeContacts)
        {
            // A direct query leaves this shared mapping unconditional, even if the other list is cached.
            cudaSolverGraph.recordRebuild(
                launchUpdateLevelSetParticleSpatialGridCellMapping, Rebuild::LevelSetParticleSpatialGridCellMapping, stream);
        }
        if (hasEligibleSphereLevelSetPairs_)
        {
            launchSearchSphereLevelSetContacts(
                cudaSolverGraph, sphereLevelSetInteractions_, sphereLevelSetVerletNeighbors_,
                spheres_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                domainLength, periodicAxes_, sphereLevelSetVerletSkin_, stream);
        }
        if (searchNodeContacts)
        {
            launchSearchLevelSetLevelSetContacts(
                cudaSolverGraph, levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                domainLength, periodicAxes_, levelSetParticleVerletSkin_, surfaceNodeVerletSkin_, stream);

            // Callbacks can inspect whether a cache is enabled. Its rebuild decision stays on device.
            if (levelSetParticleVerletSkin_ > 0)
            {
                levelSetLevelSetInteractions_.markParticleNeighborCacheValid();
            }
            if (surfaceNodeVerletSkin_ > 0)
            {
                levelSetLevelSetInteractions_.markSurfaceNodeNeighborCacheValid();
            }
        }
    }

    void DEMSolver::captureContactHistoryGpu(cudaStream_t stream)
    {
        const bool searchNodeContacts = executionMode_ == DEMExecutionMode::Gpu && hasEligibleLevelSetLevelSetPairs_;
        if (hasEligibleSphereSpherePairs_)
        {
            sphereSphereInteractions_.captureContactHistory(stream);
        }
        if (hasEligibleSphereLevelSetPairs_)
        {
            sphereLevelSetInteractions_.captureContactHistory(stream);
        }
        if (searchNodeContacts)
        {
            levelSetLevelSetInteractions_.captureContactHistory(stream);
        }
    }

    void DEMSolver::launchContactSearchGpu(cudaStream_t stream)
    {
        const bool searchNodeContacts = executionMode_ == DEMExecutionMode::Gpu && hasEligibleLevelSetLevelSetPairs_;
        if (!hasEligibleSphereSpherePairs_ && !hasEligibleSphereLevelSetPairs_ && !searchNodeContacts)
        {
            return;
        }
        cudaSolverGraph_->launchSearch([&](cudaStream_t searchStream)
        {
            launchContactSearchPassesGpu(searchStream);
        }, stream);
    }

    void DEMSolver::finishContactSearchGpu(cudaStream_t stream)
    {
        while (!cudaSolverGraph_->finishSearch(stream))
        {
            prepareCudaSolverGraph(stream);
            // The new graph owns a new clock. Restore it without applying motion a second time.
            cudaSolverGraph_->uploadEvaluationStep(stepIndex_, stream);
            launchContactSearchGpu(stream);
        }
    }

    void DEMSolver::advanceGpuSteps(std::size_t targetStepIndex, const std::function<bool()>& shouldYield)
    {
        if (stepFailure_)
        {
            std::rethrow_exception(stepFailure_);
        }
        if (state_ != DEMSolverState::Stepping || executionMode_ != DEMExecutionMode::Gpu)
        {
            throw std::logic_error("GPU advancement requires an initialized GPU solver.");
        }
        if (targetStepIndex < stepIndex_ || targetStepIndex > totalSteps_)
        {
            throw std::out_of_range("The GPU target step is outside the current run.");
        }
        if (targetStepIndex == stepIndex_)
        {
            return;
        }

        const cudaStream_t stream = cudaStreamPerThread;
        const auto recordMotionAndHistory = [&](cudaStream_t driftStream)
        {
            launchIntegrateVelocitiesGpu(driftStream);
            launchIntegratePosesGpu(driftStream);
            applyPrescribedMotionGpu(
                DEMParticleMotionDevice<SphereStorage>::fromStorage(spheres_),
                DEMParticleMotionDevice<LevelSetParticleStorage>::fromStorage(levelSetParticles_),
                cudaSolverGraph_->evaluationStepDevice(), driftStream);
            captureContactHistoryGpu(driftStream);
        };
        const auto recordSearch = [&](cudaStream_t searchStream)
        {
            launchContactSearchPassesGpu(searchStream);
        };
        const auto recordLoadsAndVelocity = [&](cudaStream_t loadStream)
        {
            updateParticleLoadsGpu(timeStep_, loadStream);
            launchIntegrateVelocitiesGpu(loadStream);
            applyStepEndpointGpu(cudaSolverGraph_->evaluationStepDevice(), loadStream);
        };

        try
        {
            bool resumeSearch = false;
            while (!cudaSolverGraph_->launchBatch(
                stepIndex_, time_, recordMotionAndHistory, recordSearch, recordLoadsAndVelocity,
                targetStepIndex, timeStep_, resumeSearch, shouldYield, stream))
            {
                // Preserve the drifted poses and the old spring history across all retries.
                prepareCudaSolverGraph(stream);
                resumeSearch = true;
            }
        }
        catch (...)
        {
            // A failed batch can contain a half-integrated step. Never publish its device tables.
            stepFailure_ = std::current_exception();
            cudaStreamSynchronize(stream);
            cudaSolverGraph_.reset();
            throw;
        }
    }

    void DEMSolver::updateParticleLoadsGpu(Real historyTimeStep, cudaStream_t stream)
    {
        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        launchClearParticleLoads(spheres_, stream);
        launchClearParticleLoads(levelSetParticles_, stream);
        if (hasEligibleSphereSpherePairs_ || sphereSphereInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                spheres_, sphereSphereInteractions_, particleMaterials_, linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep, stream);
        }
        if (hasEligibleSphereLevelSetPairs_ || sphereLevelSetInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                spheres_, levelSetParticles_, sphereLevelSetInteractions_, particleMaterials_,
                linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep, stream);
        }
        if (hasEligibleLevelSetLevelSetPairs_ || levelSetLevelSetInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                levelSetParticles_, levelSetLevelSetInteractions_, levelSetContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep, stream);
        }
        throwOnCudaError(cudaGetLastError());

        const DEMParticleStatesDevice<SphereStorage> sphereStates(spheres_);
        const DEMParticleStatesDevice<LevelSetParticleStorage> levelSetStates(levelSetParticles_);
        applyExternalLoadsGpu(
            sphereStates, levelSetStates, sphereSphereInteractions_,
            sphereLevelSetInteractions_, levelSetLevelSetInteractions_, cudaSolverGraph_->evaluationStepDevice(), stream);
        applyCouplingGpu(sphereStates, levelSetStates, stream);
    }

    void DEMSolver::launchIntegrateVelocitiesGpu(cudaStream_t stream)
    {
        const Real halfTimeStep = 0.5 * timeStep_;
        launchIntegrateParticleVelocities(spheres_, gravity_, halfTimeStep, stream);
        launchIntegrateParticleVelocities(levelSetParticles_, gravity_, halfTimeStep, stream);
        throwOnCudaError(cudaGetLastError());
    }

    void DEMSolver::launchIntegratePosesGpu(cudaStream_t stream)
    {
        launchIntegrateParticlePoses(spheres_, timeStep_, stream);
        launchIntegrateParticlePoses(levelSetParticles_, timeStep_, stream);
        throwOnCudaError(cudaGetLastError());
    }
} // namespace fundem
