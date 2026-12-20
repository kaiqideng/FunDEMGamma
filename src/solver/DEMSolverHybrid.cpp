/// @file DEMSolverHybrid.cpp
#include "DEMSolver.h"

#include "data/CudaStatus.h"
#include "execution/cpu/contactSearch.h"
#include "execution/cpu/interactionForceAssembly.h"
#include "execution/cpu/motionIntegration.h"
#include "execution/cpu/updateParticleGridCellMapping.h"
#include "execution/gpu/contactSearchKernel.h"
#include "execution/gpu/interactionForceAssemblyKernel.h"
#include "execution/gpu/motionIntegrationKernel.h"
#include "execution/gpu/updateParticleGridCellMappingKernel.h"
#include "execution/sharedCore/periodicBoundary.h"

#include <utility>

namespace fundem
{
    void DEMSolver::updateParticleGridCellMappingsHybrid(cudaStream_t stream)
    {
        DEMParticleMotionHost<LevelSetParticle> levelSetParticleMotion;
        levelSetParticleMotion.particles_ = &levelSetParticles_;
        levelSetParticleMotion.size_ = levelSetParticles_.size();
        applyPrescribedMotionHybrid(
            spheres_.device<
                PointMass::PositionField, RigidBody::OrientationField,
                PointMass::VelocityField, RigidBody::AngularVelocityField>(),
            levelSetParticleMotion, stepIndex_, stream);

        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        // Mixed neighbor checks require this step's prescribed level-set positions on the device.
        if (hasEligibleSphereLevelSetPairs_ || sphereLevelSetInteractions_.bonds().size() != 0)
        {
            levelSetParticles_.upload<PointMass::PositionField, RigidBody::OrientationField,
                                      PointMass::VelocityField, RigidBody::AngularVelocityField>(stream);
        }
        launchCheckContactVerletNeighbors(
            sphereSphereVerletNeighbors_, sphereLevelSetVerletNeighbors_, levelSetLevelSetInteractions_,
            spheres_, levelSetParticles_, geometries_,
            hasEligibleSphereSpherePairs_ ? sphereSphereVerletSkin_ : 0,
            hasEligibleSphereLevelSetPairs_ ? sphereLevelSetVerletSkin_ : 0,
            0, 0, stream);
        if (hasEligibleLevelSetLevelSetPairs_ && levelSetParticleVerletSkin_ > 0)
        {
            launchCheckLevelSetParticleVerletNeighbors(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_,
                levelSetParticleVerletSkin_, surfaceNodeVerletSkin_);
        }

        // The two queries share this mapping. Rebuilding the node list alone only needs the particle pairs.
        const bool sphereLevelSetSearchNeedsSpatialGrid = hasEligibleSphereLevelSetPairs_ &&
            (sphereLevelSetVerletSkin_ == 0 || !sphereLevelSetVerletNeighbors_.hasValidNeighbors());
        const bool levelSetLevelSetSearchNeedsSpatialGrid = hasEligibleLevelSetLevelSetPairs_ &&
            (levelSetParticleVerletSkin_ == 0 || !levelSetLevelSetInteractions_.hasValidParticleNeighborCache());
        const bool sphereSphereSearchNeedsSpatialGrid = hasEligibleSphereSpherePairs_ &&
            (sphereSphereVerletSkin_ == 0 || !sphereSphereVerletNeighbors_.hasValidNeighbors());
        if (sphereSphereSearchNeedsSpatialGrid)
        {
            launchUpdateParticleGridCellMapping(
                sphereSpatialGrid_, spheres_, domainLength, periodicAxes_, stream);
        }
        if (sphereLevelSetSearchNeedsSpatialGrid || levelSetLevelSetSearchNeedsSpatialGrid)
        {
            if (hasPeriodicAxes(periodicAxes_))
            {
                launchUpdateParticleGridCellMapping(
                    levelSetParticleSpatialGrid_, levelSetParticles_, domainLength, periodicAxes_);
            }
            else
            {
                launchUpdateParticleGridCellMapping(levelSetParticleSpatialGrid_, levelSetParticles_);
            }
        }
        if (sphereLevelSetSearchNeedsSpatialGrid)
        {
            levelSetParticleSpatialGrid_.upload(stream);
        }
        throwOnCudaError(cudaGetLastError());
    }

    void DEMSolver::updateParticleLoadsHybrid(Real historyTimeStep, cudaStream_t stream)
    {
        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        if (hasEligibleSphereSpherePairs_)
        {
            sphereSphereInteractions_.captureContactHistory(stream);
        }
        if (hasEligibleSphereLevelSetPairs_)
        {
            sphereLevelSetInteractions_.captureContactHistory(stream);
        }
        if (hasEligibleLevelSetLevelSetPairs_)
        {
            levelSetLevelSetInteractions_.captureContactHistory();
        }

        constexpr bool k_assembleForcesImmediately = true;
        int sphereSphereContactCount = 0;
        if (hasEligibleSphereSpherePairs_)
        {
            sphereSphereContactCount = launchSearchSphereSphereContacts(
                sphereSphereInteractions_, sphereSphereVerletNeighbors_, spheres_, sphereSpatialGrid_,
                domainLength, periodicAxes_, sphereSphereVerletSkin_, k_assembleForcesImmediately, stream);
        }
        launchClearParticleLoads(spheres_, stream);
        if (sphereSphereContactCount != 0 || sphereSphereInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                spheres_, sphereSphereInteractions_, particleMaterials_, linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, sphereSphereContactCount, historyTimeStep, stream);
        }

        int sphereLevelSetContactCount = 0;
        if (hasEligibleSphereLevelSetPairs_)
        {
            sphereLevelSetContactCount = launchSearchSphereLevelSetContacts(
                sphereLevelSetInteractions_, sphereLevelSetVerletNeighbors_, spheres_, levelSetParticles_,
                geometries_, levelSetParticleSpatialGrid_, domainLength, periodicAxes_,
                sphereLevelSetVerletSkin_, k_assembleForcesImmediately, stream);
        }
        const bool hasMixedLoads = sphereLevelSetContactCount != 0 || sphereLevelSetInteractions_.bonds().size() != 0;
        if (hasMixedLoads)
        {
            launchClearParticleLoads(levelSetParticles_, stream);
            launchAssembleInteractionForces(
                spheres_, levelSetParticles_, sphereLevelSetInteractions_, particleMaterials_,
                linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, sphereLevelSetContactCount, historyTimeStep, stream);
        }
        throwOnCudaError(cudaGetLastError());

        // The host search reads poses only. Let device loads finish before accumulating the host contribution.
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

    void DEMSolver::launchIntegrateVelocitiesHybrid(Real timeStep, cudaStream_t stream)
    {
        launchIntegrateParticleVelocities(spheres_, gravity_, timeStep, stream);
        throwOnCudaError(cudaGetLastError());
        launchIntegrateParticleVelocities(levelSetParticles_, gravity_, timeStep);
    }

    void DEMSolver::launchIntegratePosesHybrid(Real timeStep, cudaStream_t stream)
    {
        launchIntegrateParticlePoses(spheres_, timeStep, stream);
        throwOnCudaError(cudaGetLastError());
        launchIntegrateParticlePoses(levelSetParticles_, timeStep);
    }
} // namespace fundem
