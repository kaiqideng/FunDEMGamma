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
        levelSetParticleMotion.size = levelSetParticles_.size();
        applyPrescribedMotionHybrid(
            spheres_.device<
                PointMass::PositionField, RigidBody::OrientationField,
                PointMass::VelocityField, RigidBody::AngularVelocityField>(),
            levelSetParticleMotion, stepIndex_, stream);

        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        if (hasPeriodicAxes(periodicAxes_))
        {
            if (sphereSphereVerletSkin_ == 0)
            {
                launchUpdateParticleGridCellMapping(sphereSpatialGrid_, spheres_, domainLength, periodicAxes_, stream);
            }
            launchUpdateParticleGridCellMapping(
                levelSetParticleSpatialGrid_, levelSetParticles_, domainLength, periodicAxes_);
        }
        else
        {
            if (sphereSphereVerletSkin_ == 0)
            {
                launchUpdateParticleGridCellMapping(sphereSpatialGrid_, spheres_, stream);
            }
            launchUpdateParticleGridCellMapping(levelSetParticleSpatialGrid_, levelSetParticles_);
        }
        // Only the mixed search needs the LevelSetParticle grid on the device.
        if (spheres_.size() != 0 && levelSetParticles_.size() != 0)
        {
            levelSetParticleSpatialGrid_.upload(stream);
        }
        throwOnCudaError(cudaGetLastError());
    }

    void DEMSolver::updateParticleLoadsHybrid(Real historyTimeStep, cudaStream_t stream)
    {
        const bool hasSphereLevelSetPairs = spheres_.size() != 0 && levelSetParticles_.size() != 0;
        sphereSphereInteractions_.captureContactHistory(stream);
        if (hasSphereLevelSetPairs)
        {
            sphereLevelSetInteractions_.captureContactHistory(stream);
        }
        levelSetLevelSetInteractions_.captureContactHistory();

        const bool usesPeriodicBoundary = hasPeriodicAxes(periodicAxes_);
        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        const int sphereSphereContactCount = launchSearchSphereSphereContacts(
            sphereSphereInteractions_, sphereSphereVerletNeighbors_, sphereSpatialGrid_, spheres_,
            domainLength, periodicAxes_, sphereSphereVerletSkin_, stream);
        launchClearParticleLoads(spheres_, stream);
        if (usesPeriodicBoundary)
        {
            launchAssembleInteractionForces(
                spheres_, sphereSphereInteractions_, particleMaterials_, linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, sphereSphereContactCount, historyTimeStep, stream);
        }
        else
        {
            launchAssembleInteractionForces(
                spheres_, sphereSphereInteractions_,
                particleMaterials_, linearContactMaterials_, bondMaterials_,
                sphereSphereContactCount, historyTimeStep, stream);
        }

        if (hasSphereLevelSetPairs)
        {
            levelSetParticles_.upload<PointMass::PositionField, RigidBody::OrientationField,
                                      PointMass::VelocityField, RigidBody::AngularVelocityField>(stream);
            const int sphereLevelSetContactCount = usesPeriodicBoundary
                ? launchSearchSphereLevelSetContacts(
                    sphereLevelSetInteractions_, spheres_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                    domainLength, periodicAxes_, stream)
                : launchSearchSphereLevelSetContacts(
                    sphereLevelSetInteractions_, spheres_, levelSetParticles_, geometries_,
                    levelSetParticleSpatialGrid_, stream);
            launchClearParticleLoads(levelSetParticles_, stream);
            if (usesPeriodicBoundary)
            {
                launchAssembleInteractionForces(
                    spheres_, levelSetParticles_, sphereLevelSetInteractions_, particleMaterials_, linearContactMaterials_,
                    bondMaterials_, minimumBoundary_, domainLength, periodicAxes_, sphereLevelSetContactCount,
                    historyTimeStep, stream);
            }
            else
            {
                launchAssembleInteractionForces(
                    spheres_, levelSetParticles_, sphereLevelSetInteractions_,
                    particleMaterials_, linearContactMaterials_, bondMaterials_,
                    sphereLevelSetContactCount, historyTimeStep, stream);
            }
            levelSetParticles_.download<PointMass::ForceField, RigidBody::TorqueField>(stream);
        }
        else
        {
            launchClearParticleLoads(levelSetParticles_);
        }

        launchSearchLevelSetParticleContactsCpu(domainLength);
        if (usesPeriodicBoundary)
        {
            launchAssembleInteractionForces(
                levelSetParticles_, levelSetLevelSetInteractions_, levelSetContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);
        }
        else
        {
            launchAssembleInteractionForces(
                levelSetParticles_, levelSetLevelSetInteractions_,
                levelSetContactMaterials_, bondMaterials_, historyTimeStep);
        }
        throwOnCudaError(cudaGetLastError());

        DEMParticleStatesHost<LevelSetParticle> hostLevelSetStates;
        hostLevelSetStates.particles_ = &levelSetParticles_;
        hostLevelSetStates.size = levelSetParticles_.size();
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
