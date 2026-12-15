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
        if (hasPeriodicAxes(periodicAxes_))
        {
            if (sphereSphereVerletSkin_ == 0)
            {
                launchUpdateParticleGridCellMapping(sphereSpatialGrid_, spheres_, domainLength, periodicAxes_, stream);
            }
            launchUpdateParticleGridCellMapping(
                levelSetParticleSpatialGrid_, levelSetParticles_, domainLength, periodicAxes_, stream);
        }
        else
        {
            if (sphereSphereVerletSkin_ == 0)
            {
                launchUpdateParticleGridCellMapping(sphereSpatialGrid_, spheres_, stream);
            }
            launchUpdateParticleGridCellMapping(levelSetParticleSpatialGrid_, levelSetParticles_, stream);
        }
        throwOnCudaError(cudaGetLastError());
    }

    void DEMSolver::updateParticleLoadsGpu(Real historyTimeStep, cudaStream_t stream)
    {
        const bool hasSphereLevelSetPairs = spheres_.size() != 0 && levelSetParticles_.size() != 0;
        sphereSphereInteractions_.captureContactHistory(stream);
        if (hasSphereLevelSetPairs)
        {
            sphereLevelSetInteractions_.captureContactHistory(stream);
        }
        levelSetLevelSetInteractions_.captureContactHistory(stream);

        const bool usesPeriodicBoundary = hasPeriodicAxes(periodicAxes_);
        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        const int sphereSphereContactCount = launchSearchSphereSphereContacts(
            sphereSphereInteractions_, sphereSphereVerletNeighbors_, sphereSpatialGrid_, spheres_,
            domainLength, periodicAxes_, sphereSphereVerletSkin_, stream);
        int sphereLevelSetContactCount = 0;
        if (hasSphereLevelSetPairs)
        {
            sphereLevelSetContactCount = usesPeriodicBoundary
                ? launchSearchSphereLevelSetContacts(
                    sphereLevelSetInteractions_, spheres_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                    domainLength, periodicAxes_, stream)
                : launchSearchSphereLevelSetContacts(
                    sphereLevelSetInteractions_, spheres_, levelSetParticles_, geometries_,
                    levelSetParticleSpatialGrid_, stream);
        }
        int levelSetLevelSetContactCount = 0;
        if (levelSetParticleNeighborSkin_ > 0)
        {
            levelSetLevelSetContactCount = launchSearchLevelSetParticleVerletContacts(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                domainLength, periodicAxes_, levelSetParticleNeighborSkin_, levelSetParticleSurfaceNodeNeighborSkin_,
                stream);
        }
        else if (usesPeriodicBoundary)
        {
            levelSetLevelSetContactCount = launchSearchLevelSetLevelSetContacts(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                domainLength, periodicAxes_, stream);
        }
        else
        {
            levelSetLevelSetContactCount = launchSearchLevelSetLevelSetContacts(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_, stream);
        }

        launchClearParticleLoads(spheres_, stream);
        launchClearParticleLoads(levelSetParticles_, stream);
        if (usesPeriodicBoundary)
        {
            launchAssembleInteractionForces(
                spheres_, sphereSphereInteractions_, particleMaterials_, linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, sphereSphereContactCount, historyTimeStep, stream);
            if (hasSphereLevelSetPairs)
            {
                launchAssembleInteractionForces(
                    spheres_, levelSetParticles_, sphereLevelSetInteractions_, particleMaterials_, linearContactMaterials_,
                    bondMaterials_, minimumBoundary_, domainLength, periodicAxes_, sphereLevelSetContactCount,
                    historyTimeStep, stream);
            }
            launchAssembleInteractionForces(
                levelSetParticles_, levelSetLevelSetInteractions_, levelSetContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, levelSetLevelSetContactCount, historyTimeStep, stream);
        }
        else
        {
            launchAssembleInteractionForces(
                spheres_, sphereSphereInteractions_, particleMaterials_, linearContactMaterials_, bondMaterials_,
                sphereSphereContactCount, historyTimeStep, stream);
            if (hasSphereLevelSetPairs)
            {
                launchAssembleInteractionForces(
                    spheres_, levelSetParticles_, sphereLevelSetInteractions_, particleMaterials_, linearContactMaterials_,
                    bondMaterials_, sphereLevelSetContactCount, historyTimeStep, stream);
            }
            launchAssembleInteractionForces(
                levelSetParticles_, levelSetLevelSetInteractions_, levelSetContactMaterials_, bondMaterials_,
                levelSetLevelSetContactCount, historyTimeStep, stream);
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
