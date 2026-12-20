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
        sphereMotion.size_ = spheres_.size();
        DEMParticleMotionHost<LevelSetParticle> levelSetParticleMotion;
        levelSetParticleMotion.particles_ = &levelSetParticles_;
        levelSetParticleMotion.size_ = levelSetParticles_.size();
        applyPrescribedMotionCpu(sphereMotion, levelSetParticleMotion, stepIndex_);

        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        if (hasEligibleSphereSpherePairs_ && sphereSphereVerletSkin_ > 0)
        {
            launchCheckSphereSphereVerletNeighbors(sphereSphereVerletNeighbors_, spheres_, sphereSphereVerletSkin_);
        }
        if (hasEligibleSphereLevelSetPairs_ && sphereLevelSetVerletSkin_ > 0)
        {
            launchCheckSphereLevelSetVerletNeighbors(
                sphereLevelSetVerletNeighbors_, spheres_, levelSetParticles_, sphereLevelSetVerletSkin_);
        }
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
            if (hasPeriodicAxes(periodicAxes_))
            {
                launchUpdateParticleGridCellMapping(
                    sphereSpatialGrid_, spheres_, domainLength, periodicAxes_);
            }
            else
            {
                launchUpdateParticleGridCellMapping(sphereSpatialGrid_, spheres_);
            }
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
    }

    void DEMSolver::updateParticleLoadsCpu(Real historyTimeStep)
    {
        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        if (hasEligibleSphereSpherePairs_)
        {
            sphereSphereInteractions_.captureContactHistory();
        }
        if (hasEligibleSphereLevelSetPairs_)
        {
            sphereLevelSetInteractions_.captureContactHistory();
        }
        if (hasEligibleLevelSetLevelSetPairs_)
        {
            levelSetLevelSetInteractions_.captureContactHistory();
        }

        int sphereSphereContactCount = 0;
        if (hasEligibleSphereSpherePairs_)
        {
            sphereSphereContactCount = launchSearchSphereSphereContacts(
                sphereSphereInteractions_, sphereSphereVerletNeighbors_, spheres_, sphereSpatialGrid_,
                domainLength, periodicAxes_, sphereSphereVerletSkin_);
        }

        int sphereLevelSetContactCount = 0;
        if (hasEligibleSphereLevelSetPairs_)
        {
            sphereLevelSetContactCount = launchSearchSphereLevelSetContacts(
                sphereLevelSetInteractions_, sphereLevelSetVerletNeighbors_, spheres_, levelSetParticles_,
                geometries_, levelSetParticleSpatialGrid_, domainLength, periodicAxes_, sphereLevelSetVerletSkin_);
        }

        int levelSetLevelSetContactCount = 0;
        if (hasEligibleLevelSetLevelSetPairs_)
        {
            levelSetLevelSetContactCount = launchSearchLevelSetLevelSetContacts(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                domainLength, periodicAxes_, levelSetParticleVerletSkin_, surfaceNodeVerletSkin_);
        }

        launchClearParticleLoads(spheres_);
        launchClearParticleLoads(levelSetParticles_);
        if (sphereSphereContactCount != 0 || sphereSphereInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                spheres_, sphereSphereInteractions_, particleMaterials_, linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);
        }
        if (sphereLevelSetContactCount != 0 || sphereLevelSetInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                spheres_, levelSetParticles_, sphereLevelSetInteractions_, particleMaterials_,
                linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);
        }
        if (levelSetLevelSetContactCount != 0 || levelSetLevelSetInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                levelSetParticles_, levelSetLevelSetInteractions_, levelSetContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);
        }

        DEMParticleStatesHost<Sphere> sphereStates;
        sphereStates.particles_ = &spheres_;
        sphereStates.size_ = spheres_.size();
        DEMParticleStatesHost<LevelSetParticle> levelSetStates;
        levelSetStates.particles_ = &levelSetParticles_;
        levelSetStates.size_ = levelSetParticles_.size();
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
