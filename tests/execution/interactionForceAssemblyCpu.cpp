/// @file interactionForceAssemblyCpu.cpp
#include "InteractionForceAssemblyCases.h"
#include "execution/cpu/interactionForceAssembly.h"

int main()
{
    using namespace fundem;
    test::InteractionForceAssemblyCase fixture;
    const auto assemble = [&]
    {
        launchAssembleInteractionForces(fixture.spheres, fixture.spherePairs,
            fixture.particleMaterials, fixture.linearMaterials, fixture.bondMaterials, fixture.k_timeStep);
        launchAssembleInteractionForces(fixture.spheres, fixture.levelSets, fixture.mixedPairs,
            fixture.particleMaterials, fixture.linearMaterials, fixture.bondMaterials, fixture.k_timeStep);
        launchAssembleInteractionForces(fixture.levelSets, fixture.levelSetPairs,
            fixture.nodeMaterials, fixture.bondMaterials, fixture.k_timeStep);
    };
    assemble();
    fixture.checkResponse(1, true);
    launchClearParticleLoads(fixture.spheres);
    launchClearParticleLoads(fixture.levelSets);
    fixture.checkClearedLoads();
    assemble();
    fixture.checkResponse(2, false);

    SphereStorage collapsedSpheres(2);
    SphereRelatedInteractionStorage collapsedPair;
    test::setUpCoincidentBondAnchors(collapsedSpheres, collapsedPair, fixture.bondMaterials.host(0));
    launchAssembleInteractionForces(collapsedSpheres, collapsedPair,
        fixture.particleMaterials, fixture.linearMaterials, fixture.bondMaterials, fixture.k_timeStep);
    test::checkCoincidentBondAnchorLoads(collapsedSpheres);

    for (bool coincidentCenters : {false, true})
    {
        for (const auto& rotation : {Quaternion::identity(), Quaternion{0.5, 0.5, 0.5, 0.5}})
        {
            SphereStorage spheres(4);
            SphereRelatedInteractionStorage interactions;
            test::setUpReversedCollapsedBonds(
                spheres, interactions, fixture.particleMaterials, fixture.bondMaterials.host(0), rotation, coincidentCenters);
            launchAssembleInteractionForces(spheres, interactions, fixture.particleMaterials, fixture.linearMaterials,
                fixture.bondMaterials, fixture.k_timeStep);
            test::checkReversedCollapsedBonds(spheres, rotation, coincidentCenters);
        }
    }

    SphereRelatedInteractionStorage emptyBatch;
    launchAssembleInteractionForces(fixture.spheres, emptyBatch,
        fixture.particleMaterials, fixture.linearMaterials, fixture.bondMaterials, fixture.k_timeStep);
    fixture.checkResponse(2, false);
}
