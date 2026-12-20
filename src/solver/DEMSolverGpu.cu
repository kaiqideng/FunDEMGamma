/// @file DEMSolverGpu.cu
#include "DEMSolver.h"

#include "data/CudaStatus.h"
#include "execution/gpu/contactSearchKernel.h"
#include "execution/gpu/interactionForceAssemblyKernel.h"
#include "execution/gpu/motionIntegrationKernel.h"
#include "execution/gpu/updateParticleGridCellMappingKernel.h"
#include "execution/sharedCore/periodicBoundary.h"

#include <utility>

namespace fundem
{
    void DEMSolver::updateParticleGridCellMappingsGpu(cudaStream_t stream)
    {
        applyPrescribedMotionGpu(
            spheres_.device<
                PointMass::PositionField, RigidBody::OrientationField,
                PointMass::VelocityField, RigidBody::AngularVelocityField>(),
            levelSetParticles_.device<
                PointMass::PositionField, RigidBody::OrientationField,
                PointMass::VelocityField, RigidBody::AngularVelocityField>(),
            stepIndex_, stream);

        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        launchCheckContactVerletNeighbors(
            sphereSphereVerletNeighbors_, sphereLevelSetVerletNeighbors_, levelSetLevelSetInteractions_,
            spheres_, levelSetParticles_, geometries_,
            hasEligibleSphereSpherePairs_ ? sphereSphereVerletSkin_ : 0,
            hasEligibleSphereLevelSetPairs_ ? sphereLevelSetVerletSkin_ : 0,
            hasEligibleLevelSetLevelSetPairs_ ? levelSetParticleVerletSkin_ : 0,
            hasEligibleLevelSetLevelSetPairs_ ? surfaceNodeVerletSkin_ : 0, stream);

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
            launchUpdateParticleGridCellMapping(
                levelSetParticleSpatialGrid_, levelSetParticles_, domainLength, periodicAxes_, stream);
        }
        throwOnCudaError(cudaGetLastError());
    }

    void DEMSolver::updateParticleLoadsGpu(Real historyTimeStep, cudaStream_t stream)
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
            levelSetLevelSetInteractions_.captureContactHistory(stream);
        }

        constexpr bool k_assembleForcesImmediately = true;
        int sphereSphereContactCount = 0;
        if (hasEligibleSphereSpherePairs_)
        {
            sphereSphereContactCount = launchSearchSphereSphereContacts(
                sphereSphereInteractions_, sphereSphereVerletNeighbors_, spheres_, sphereSpatialGrid_,
                domainLength, periodicAxes_, sphereSphereVerletSkin_, k_assembleForcesImmediately, stream);
        }

        int sphereLevelSetContactCount = 0;
        if (hasEligibleSphereLevelSetPairs_)
        {
            sphereLevelSetContactCount = launchSearchSphereLevelSetContacts(
                sphereLevelSetInteractions_, sphereLevelSetVerletNeighbors_, spheres_, levelSetParticles_,
                geometries_, levelSetParticleSpatialGrid_, domainLength, periodicAxes_,
                sphereLevelSetVerletSkin_, k_assembleForcesImmediately, stream);
        }

        int levelSetLevelSetContactCount = 0;
        if (hasEligibleLevelSetLevelSetPairs_)
        {
            levelSetLevelSetContactCount = launchSearchLevelSetLevelSetContacts(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                domainLength, periodicAxes_,
                levelSetParticleVerletSkin_, surfaceNodeVerletSkin_, k_assembleForcesImmediately, stream);
        }

        launchClearParticleLoads(spheres_, stream);
        launchClearParticleLoads(levelSetParticles_, stream);
        if (sphereSphereContactCount != 0 || sphereSphereInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                spheres_, sphereSphereInteractions_, particleMaterials_, linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, sphereSphereContactCount, historyTimeStep, stream);
        }
        if (sphereLevelSetContactCount != 0 || sphereLevelSetInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                spheres_, levelSetParticles_, sphereLevelSetInteractions_, particleMaterials_,
                linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, sphereLevelSetContactCount, historyTimeStep, stream);
        }
        if (levelSetLevelSetContactCount != 0 || levelSetLevelSetInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                levelSetParticles_, levelSetLevelSetInteractions_, levelSetContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, levelSetLevelSetContactCount, historyTimeStep, stream);
        }
        throwOnCudaError(cudaGetLastError());

        const DEMParticleStatesDevice<SphereStorage> sphereStates{
            std::as_const(spheres_).device<
                PointMass::PositionField, RigidBody::OrientationField,
                PointMass::VelocityField, RigidBody::AngularVelocityField>(),
            spheres_.device<PointMass::ForceField, RigidBody::TorqueField>()};
        const DEMParticleStatesDevice<LevelSetParticleStorage> levelSetStates{
            std::as_const(levelSetParticles_).device<
                PointMass::PositionField, RigidBody::OrientationField,
                PointMass::VelocityField, RigidBody::AngularVelocityField>(),
            levelSetParticles_.device<PointMass::ForceField, RigidBody::TorqueField>()};
        applyExternalLoadsGpu(
            sphereStates, levelSetStates, sphereSphereInteractions_,
            sphereLevelSetInteractions_, levelSetLevelSetInteractions_, stepIndex_, stream);
        applyCouplingGpu(sphereStates, levelSetStates, stream);
    }

    void DEMSolver::launchIntegrateVelocitiesGpu(Real timeStep, cudaStream_t stream)
    {
        launchIntegrateParticleVelocities(spheres_, gravity_, timeStep, stream);
        launchIntegrateParticleVelocities(levelSetParticles_, gravity_, timeStep, stream);
        throwOnCudaError(cudaGetLastError());
    }

    void DEMSolver::launchIntegratePosesGpu(Real timeStep, cudaStream_t stream)
    {
        launchIntegrateParticlePoses(spheres_, timeStep, stream);
        launchIntegrateParticlePoses(levelSetParticles_, timeStep, stream);
        throwOnCudaError(cudaGetLastError());
    }
} // namespace fundem
