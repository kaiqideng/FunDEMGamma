/// @file DEMSolverCpu.cpp
#include "DEMSolver.h"

#include "execution/cpu/contactSearch.h"
#include "execution/cpu/interactionForceAssembly.h"
#include "execution/cpu/motionIntegration.h"
#include "execution/cpu/updateParticleGridCellMapping.h"
#include "execution/sharedCore/periodicBoundary.h"

namespace fundem
{
    void DEMSolver::updateParticleGridCellMappingsCpu()
    {
        DEMParticleMotionHost<Sphere> sphereMotion;
        sphereMotion.particles_ = &spheres_;
        sphereMotion.size = spheres_.size();
        DEMParticleMotionHost<LevelSetParticle> levelSetParticleMotion;
        levelSetParticleMotion.particles_ = &levelSetParticles_;
        levelSetParticleMotion.size = levelSetParticles_.size();
        applyPrescribedMotionCpu(sphereMotion, levelSetParticleMotion, stepIndex_);

        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        if (hasPeriodicAxes(periodicAxes_))
        {
            launchUpdateParticleGridCellMapping(sphereSpatialGrid_, spheres_, domainLength, periodicAxes_);
            launchUpdateParticleGridCellMapping(
                levelSetParticleSpatialGrid_, levelSetParticles_, domainLength, periodicAxes_);
        }
        else
        {
            launchUpdateParticleGridCellMapping(sphereSpatialGrid_, spheres_);
            launchUpdateParticleGridCellMapping(levelSetParticleSpatialGrid_, levelSetParticles_);
        }
    }

    void DEMSolver::updateParticleLoadsCpu(Real historyTimeStep)
    {
        sphereSphereInteractions_.captureContactHistory();
        sphereLevelSetInteractions_.captureContactHistory();
        levelSetLevelSetInteractions_.captureContactHistory();

        const bool usesPeriodicBoundary = hasPeriodicAxes(periodicAxes_);
        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        launchClearParticleLoads(spheres_);
        launchClearParticleLoads(levelSetParticles_);

        if (usesPeriodicBoundary)
        {
            launchSearchSphereSphereContacts(
                sphereSphereInteractions_, spheres_, sphereSpatialGrid_, domainLength, periodicAxes_);
            launchAssembleInteractionForces(
                spheres_, sphereSphereInteractions_, particleMaterials_, linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);

            launchSearchSphereLevelSetContacts(
                sphereLevelSetInteractions_, spheres_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                domainLength, periodicAxes_);
            launchAssembleInteractionForces(
                spheres_, levelSetParticles_, sphereLevelSetInteractions_, particleMaterials_, linearContactMaterials_,
                bondMaterials_, minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);

            launchSearchLevelSetLevelSetContacts(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                domainLength, periodicAxes_);
            launchAssembleInteractionForces(
                levelSetParticles_, levelSetLevelSetInteractions_, levelSetContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);
        }
        else
        {
            launchSearchSphereSphereContacts(sphereSphereInteractions_, spheres_, sphereSpatialGrid_);
            launchAssembleInteractionForces(spheres_, sphereSphereInteractions_, particleMaterials_,
                                            linearContactMaterials_, bondMaterials_, historyTimeStep);

            launchSearchSphereLevelSetContacts(sphereLevelSetInteractions_, spheres_, levelSetParticles_,
                                               geometries_, levelSetParticleSpatialGrid_);
            launchAssembleInteractionForces(spheres_, levelSetParticles_, sphereLevelSetInteractions_,
                                            particleMaterials_, linearContactMaterials_, bondMaterials_,
                                            historyTimeStep);

            launchSearchLevelSetLevelSetContacts(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_);
            launchAssembleInteractionForces(
                levelSetParticles_, levelSetLevelSetInteractions_, levelSetContactMaterials_,
                bondMaterials_, historyTimeStep);
        }

        DEMParticleStatesHost<Sphere> sphereStates;
        sphereStates.particles_ = &spheres_;
        sphereStates.size = spheres_.size();
        DEMParticleStatesHost<LevelSetParticle> levelSetStates;
        levelSetStates.particles_ = &levelSetParticles_;
        levelSetStates.size = levelSetParticles_.size();
        applyExternalLoadsCpu(
            sphereStates, levelSetStates, sphereSphereInteractions_,
            sphereLevelSetInteractions_, levelSetLevelSetInteractions_, stepIndex_);
        applyCouplingCpu(sphereStates, levelSetStates);
    }

    void DEMSolver::launchIntegrateVelocitiesCpu(Real timeStep)
    {
        launchIntegrateParticleVelocities(spheres_, gravity_, timeStep);
        launchIntegrateParticleVelocities(levelSetParticles_, gravity_, timeStep);
    }

    void DEMSolver::launchIntegratePosesCpu(Real timeStep)
    {
        launchIntegrateParticlePoses(spheres_, timeStep);
        launchIntegrateParticlePoses(levelSetParticles_, timeStep);
    }
} // namespace fundem
