/// @file DEMSolverCpu.cpp
#include "DEMSolver.h"

#include "execution/cpu/contactSearch.h"
#include "execution/cpu/interactionForceAssembly.h"
#include "execution/cpu/motionIntegration.h"
#include "execution/cpu/updateParticleSpatialGridCellMapping.h"

namespace fundem
{
    void DEMSolver::prepareParticleInteractionsCpu()
    {
        const DEMParticleMotionHost<Sphere> sphereMotion(spheres_);
        const DEMParticleMotionHost<LevelSetParticle> levelSetParticleMotion(levelSetParticles_);
        applyPrescribedMotionCpu(sphereMotion, levelSetParticleMotion, stepIndex_);

        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        if (hasEligibleSphereSpherePairs_)
        {
            sphereSphereInteractions_.captureContactHistory();
            launchSearchSphereSphereContacts(
                sphereSphereInteractions_, sphereSphereVerletNeighbors_, sphereSpatialGrid_, spheres_,
                domainLength, periodicAxes_, sphereSphereVerletSkin_);
        }

        if (hasEligibleSphereLevelSetPairs_)
        {
            sphereLevelSetInteractions_.captureContactHistory();
            if (sphereLevelSetVerletSkin_ > 0)
            {
                launchCheckSphereLevelSetVerletNeighbors(
                    sphereLevelSetVerletNeighbors_, spheres_, levelSetParticles_, sphereLevelSetVerletSkin_);
            }
        }
        if (hasEligibleLevelSetLevelSetPairs_)
        {
            levelSetLevelSetInteractions_.captureContactHistory();
            if (levelSetParticleVerletSkin_ > 0)
            {
                launchCheckLevelSetParticleVerletNeighbors(
                    levelSetLevelSetInteractions_, levelSetParticles_, geometries_,
                    levelSetParticleVerletSkin_, surfaceNodeVerletSkin_);
            }
        }

        // Direct searches leave the list invalid. Remap the shared spatial grid at most once.
        const bool sphereLevelSetSearchNeedsSpatialGrid =
            hasEligibleSphereLevelSetPairs_ && !sphereLevelSetVerletNeighbors_.hasValidNeighbors();
        const bool levelSetLevelSetSearchNeedsSpatialGrid =
            hasEligibleLevelSetLevelSetPairs_ && !levelSetLevelSetInteractions_.hasValidParticleNeighborCache();
        if (sphereLevelSetSearchNeedsSpatialGrid || levelSetLevelSetSearchNeedsSpatialGrid)
        {
            launchUpdateParticleSpatialGridCellMapping(
                levelSetParticleSpatialGrid_, levelSetParticles_, domainLength, periodicAxes_);
        }

        if (hasEligibleSphereLevelSetPairs_)
        {
            launchSearchSphereLevelSetContacts(
                sphereLevelSetInteractions_, sphereLevelSetVerletNeighbors_, spheres_, levelSetParticles_,
                geometries_, levelSetParticleSpatialGrid_, domainLength, periodicAxes_, sphereLevelSetVerletSkin_);
        }

        if (hasEligibleLevelSetLevelSetPairs_)
        {
            launchSearchLevelSetLevelSetContacts(
                levelSetLevelSetInteractions_, levelSetParticles_, geometries_, levelSetParticleSpatialGrid_,
                domainLength, periodicAxes_, levelSetParticleVerletSkin_, surfaceNodeVerletSkin_);
        }
    }

    void DEMSolver::updateParticleLoadsCpu(Real historyTimeStep)
    {
        const Vec3 domainLength = maximumBoundary_ - minimumBoundary_;
        launchClearParticleLoads(spheres_);
        launchClearParticleLoads(levelSetParticles_);
        if ((hasEligibleSphereSpherePairs_ && sphereSphereInteractions_.contactCount() != 0) ||
            sphereSphereInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                spheres_, sphereSphereInteractions_, particleMaterials_, linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);
        }
        if ((hasEligibleSphereLevelSetPairs_ && sphereLevelSetInteractions_.contactCount() != 0) ||
            sphereLevelSetInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                spheres_, levelSetParticles_, sphereLevelSetInteractions_, particleMaterials_,
                linearContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);
        }
        if ((hasEligibleLevelSetLevelSetPairs_ && levelSetLevelSetInteractions_.contactCount() != 0) ||
            levelSetLevelSetInteractions_.bonds().size() != 0)
        {
            launchAssembleInteractionForces(
                levelSetParticles_, levelSetLevelSetInteractions_, levelSetContactMaterials_, bondMaterials_,
                minimumBoundary_, domainLength, periodicAxes_, historyTimeStep);
        }

        const DEMParticleStatesHost<Sphere> sphereStates(spheres_);
        const DEMParticleStatesHost<LevelSetParticle> levelSetStates(levelSetParticles_);
        applyExternalLoadsCpu(
            sphereStates, levelSetStates, sphereSphereInteractions_,
            sphereLevelSetInteractions_, levelSetLevelSetInteractions_, stepIndex_);
        applyCouplingCpu(sphereStates, levelSetStates);
    }

    void DEMSolver::launchIntegrateVelocitiesCpu()
    {
        const Real halfTimeStep = 0.5 * timeStep_;
        launchIntegrateParticleVelocities(spheres_, gravity_, halfTimeStep);
        launchIntegrateParticleVelocities(levelSetParticles_, gravity_, halfTimeStep);
    }

    void DEMSolver::launchIntegratePosesCpu()
    {
        launchIntegrateParticlePoses(spheres_, timeStep_);
        launchIntegrateParticlePoses(levelSetParticles_, timeStep_);
    }
} // namespace fundem
