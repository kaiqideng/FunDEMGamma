/// @file DEMSolverHybrid.cpp
#include "DEMSolver.h"

#include "data/CudaStatus.h"
#include "execution/cpu/contactSearch.h"
#include "execution/cpu/interactionForceAssembly.h"
#include "execution/cpu/motionIntegration.h"
#include "execution/cpu/updateParticleGridCellMapping.h"
#include "execution/gpu/interactionForceAssemblyKernel.h"
#include "execution/gpu/motionIntegrationKernel.h"

#include <utility>

namespace fundem
{
    void DEMSolver::prepareParticleInteractionsHybrid(cudaStream_t stream)
    {
        demStepGraph_->uploadEvaluationStep(stepIndex_, stream);
        DEMParticleMotionHost<LevelSetParticle> levelSetParticleMotion;
        levelSetParticleMotion.particles_ = &levelSetParticles_;
        levelSetParticleMotion.size_ = levelSetParticles_.size();
        applyPrescribedMotionHybrid(
            spheres_.device<
                PointMass::PositionField, RigidBody::OrientationField,
                PointMass::VelocityField, RigidBody::AngularVelocityField>(),
            levelSetParticleMotion, stepIndex_, stream);

        // Mixed neighbor checks require this step's prescribed level-set positions on the device.
        if (hasEligibleSphereLevelSetPairs_ || sphereLevelSetInteractions_.bonds().size() != 0)
        {
            levelSetParticles_.upload<PointMass::PositionField, RigidBody::OrientationField,
                                      PointMass::VelocityField, RigidBody::AngularVelocityField>(stream);
        }
        launchContactSearchGpu(stream);

        // The captured GPU mapping uses device rows and its own occupied counts. Host remapping
        // changes only the CPU rows and the host ends, so both grids can be updated concurrently.
        if (hasEligibleLevelSetLevelSetPairs_)
        {
            levelSetLevelSetInteractions_.captureContactHistory();
            if (levelSetParticleVerletSkin_ > 0)
            {
                launchCheckLevelSetParticleVerletNeighbors(
                    levelSetLevelSetInteractions_, levelSetParticles_, geometries_,
                    levelSetParticleVerletSkin_, surfaceNodeVerletSkin_);
            }
            if (!levelSetLevelSetInteractions_.hasValidParticleNeighborCache())
            {
                const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
                launchUpdateParticleGridCellMapping(
                    levelSetParticleSpatialGrid_, levelSetParticles_, domainLength, periodicAxes_);
            }
        }
        finishContactSearchGpu(stream);
        throwOnCudaError(cudaGetLastError());
    }

    void DEMSolver::updateParticleLoadsHybrid(Real historyTimeStep, cudaStream_t stream)
    {
        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        launchClearParticleLoads(spheres_, stream);
        if (hasEligibleSphereSpherePairs_ || sphereSphereInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                spheres_, sphereSphereInteractions_, particleMaterials_, linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep, stream);
        }

        const bool hasMixedLoads = hasEligibleSphereLevelSetPairs_ || sphereLevelSetInteractions_.bonds().size() != 0;
        if (hasMixedLoads)
        {
            launchClearParticleLoads(levelSetParticles_, stream);
            launchAssembleInteractionForces(
                spheres_, levelSetParticles_, sphereLevelSetInteractions_, particleMaterials_,
                linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep, stream);
        }
        throwOnCudaError(cudaGetLastError());

        // Overlap the host node search with device force assembly. Merge both contributions afterwards.
        int levelSetLevelSetContactCount = 0;
        if (hasEligibleLevelSetLevelSetPairs_)
        {
            levelSetLevelSetContactCount = launchSearchLevelSetLevelSetContacts(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                domainLength, periodicAxes_, levelSetParticleVerletSkin_, surfaceNodeVerletSkin_);
        }
        if (hasMixedLoads)
        {
            levelSetParticles_.download<PointMass::ForceField, RigidBody::TorqueField>(stream);
        }
        else
        {
            launchClearParticleLoads(levelSetParticles_);
        }
        if (levelSetLevelSetContactCount != 0 || levelSetLevelSetInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                levelSetParticles_, levelSetLevelSetInteractions_, levelSetContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);
        }

        DEMParticleStatesHost<LevelSetParticle> hostLevelSetStates;
        hostLevelSetStates.particles_ = &levelSetParticles_;
        hostLevelSetStates.size_ = levelSetParticles_.size();
        const DEMParticleStatesDevice<SphereStorage> deviceSphereStates{
            std::as_const(spheres_).device<
                PointMass::PositionField, RigidBody::OrientationField,
                PointMass::VelocityField, RigidBody::AngularVelocityField>(),
            spheres_.device<PointMass::ForceField, RigidBody::TorqueField>()};
        applyExternalLoadsHybrid(
            deviceSphereStates, hostLevelSetStates, sphereSphereInteractions_,
            sphereLevelSetInteractions_, levelSetLevelSetInteractions_.viewHost(), stepIndex_, stream);
        applyCouplingCpu({}, hostLevelSetStates);
        applyCouplingGpu(deviceSphereStates, {}, stream);
    }

    void DEMSolver::launchIntegrateVelocitiesHybrid(cudaStream_t stream)
    {
        const Real halfTimeStep = 0.5 * timeStep_;
        launchIntegrateParticleVelocities(spheres_, gravity_, halfTimeStep, stream);
        throwOnCudaError(cudaGetLastError());
        launchIntegrateParticleVelocities(levelSetParticles_, gravity_, halfTimeStep);
    }

    void DEMSolver::launchIntegratePosesHybrid(cudaStream_t stream)
    {
        launchIntegrateParticlePoses(spheres_, timeStep_, stream);
        throwOnCudaError(cudaGetLastError());
        launchIntegrateParticlePoses(levelSetParticles_, timeStep_);
    }
} // namespace fundem
