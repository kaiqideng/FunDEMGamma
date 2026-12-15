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
            if (sphereSphereVerletSkin_ == 0)
            {
                launchUpdateParticleGridCellMapping(sphereSpatialGrid_, spheres_, domainLength, periodicAxes_);
            }
            launchUpdateParticleGridCellMapping(
                levelSetParticleSpatialGrid_, levelSetParticles_, domainLength, periodicAxes_);
        }
        else
        {
            if (sphereSphereVerletSkin_ == 0)
            {
                launchUpdateParticleGridCellMapping(sphereSpatialGrid_, spheres_);
            }
            launchUpdateParticleGridCellMapping(levelSetParticleSpatialGrid_, levelSetParticles_);
        }
    }

    void DEMSolver::updateParticleLoadsCpu(Real historyTimeStep)
    {
        const bool hasSphereLevelSetPairs = spheres_.size() != 0 && levelSetParticles_.size() != 0;
        sphereSphereInteractions_.captureContactHistory();
        if (hasSphereLevelSetPairs)
        {
            sphereLevelSetInteractions_.captureContactHistory();
        }
        levelSetLevelSetInteractions_.captureContactHistory();

        const bool usesPeriodicBoundary = hasPeriodicAxes(periodicAxes_);
        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        launchClearParticleLoads(spheres_);
        launchClearParticleLoads(levelSetParticles_);

        launchSearchSphereSphereContacts(
            sphereSphereInteractions_, sphereSphereVerletNeighbors_, sphereSpatialGrid_, spheres_,
            domainLength, periodicAxes_, sphereSphereVerletSkin_);
        if (usesPeriodicBoundary)
        {
            launchAssembleInteractionForces(
                spheres_, sphereSphereInteractions_, particleMaterials_, linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);

            if (hasSphereLevelSetPairs)
            {
                launchSearchSphereLevelSetContacts(
                    sphereLevelSetInteractions_, spheres_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                    domainLength, periodicAxes_);
                launchAssembleInteractionForces(
                    spheres_, levelSetParticles_, sphereLevelSetInteractions_, particleMaterials_, linearContactMaterials_,
                    bondMaterials_, minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);
            }

            launchSearchLevelSetParticleContactsCpu(domainLength);
            launchAssembleInteractionForces(
                levelSetParticles_, levelSetLevelSetInteractions_, levelSetContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);
        }
        else
        {
            launchAssembleInteractionForces(spheres_, sphereSphereInteractions_, particleMaterials_,
                                            linearContactMaterials_, bondMaterials_, historyTimeStep);

            if (hasSphereLevelSetPairs)
            {
                launchSearchSphereLevelSetContacts(
                    sphereLevelSetInteractions_, spheres_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_);
                launchAssembleInteractionForces(
                    spheres_, levelSetParticles_, sphereLevelSetInteractions_, particleMaterials_, linearContactMaterials_,
                    bondMaterials_, historyTimeStep);
            }

            launchSearchLevelSetParticleContactsCpu(domainLength);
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

    void DEMSolver::launchSearchLevelSetParticleContactsCpu(const Vec3& domainLength)
    {
        if (levelSetParticleNeighborSkin_ > 0)
        {
            launchSearchLevelSetParticleVerletContacts(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                domainLength, periodicAxes_, levelSetParticleNeighborSkin_, levelSetParticleSurfaceNodeNeighborSkin_);
        }
        else if (hasPeriodicAxes(periodicAxes_))
        {
            launchSearchLevelSetLevelSetContacts(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                domainLength, periodicAxes_);
        }
        else
        {
            launchSearchLevelSetLevelSetContacts(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_);
        }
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
