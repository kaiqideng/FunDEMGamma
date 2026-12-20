/// @file interactionForceAssemblyCpu.cpp
#include "InteractionForceAssemblyCases.h"
#include "execution/cpu/interactionForceAssembly.h"

int main()
{
    using namespace fundem;
    test::InteractionForceAssemblyCase fixture;
    const auto assemble = [&]
    {
        launchAssembleInteractionForces(fixture.spheres_, fixture.spherePairs_,
            fixture.particleMaterials_, fixture.linearMaterials_, fixture.bondMaterials_, fixture.k_timeStep);
        launchAssembleInteractionForces(fixture.spheres_, fixture.levelSets_, fixture.mixedPairs_,
            fixture.particleMaterials_, fixture.linearMaterials_, fixture.bondMaterials_, fixture.k_timeStep);
        launchAssembleInteractionForces(fixture.levelSets_, fixture.levelSetPairs_,
            fixture.nodeMaterials_, fixture.bondMaterials_, fixture.k_timeStep);
    };
    assemble();
    fixture.checkResponse(1, true);
    launchClearParticleLoads(fixture.spheres_);
    launchClearParticleLoads(fixture.levelSets_);
    fixture.checkClearedLoads();
    assemble();
    fixture.checkResponse(2, false);

    SphereStorage collapsedSpheres(2);
    SphereRelatedInteractionStorage collapsedPair;
    test::setUpCoincidentBondAnchors(collapsedSpheres, collapsedPair, fixture.bondMaterials_.host(0));
    launchAssembleInteractionForces(collapsedSpheres, collapsedPair,
        fixture.particleMaterials_, fixture.linearMaterials_, fixture.bondMaterials_, fixture.k_timeStep);
    test::checkCoincidentBondAnchorLoads(collapsedSpheres);

    for (bool coincidentCenters : {false, true})
    {
        for (const auto& rotation : {Quaternion::identity(), Quaternion{0.5, 0.5, 0.5, 0.5}})
        {
            SphereStorage spheres(4);
            SphereRelatedInteractionStorage interactions;
            test::setUpReversedCollapsedBonds(spheres,
                                              interactions,
                                              fixture.particleMaterials_,
                                              fixture.bondMaterials_.host(0),
                                              rotation,
                                              coincidentCenters);
            launchAssembleInteractionForces(spheres, interactions, fixture.particleMaterials_, fixture.linearMaterials_,
                fixture.bondMaterials_, fixture.k_timeStep);
            test::checkReversedCollapsedBonds(spheres, rotation, coincidentCenters);
        }
    }

    SphereRelatedInteractionStorage emptyBatch;
    launchAssembleInteractionForces(fixture.spheres_, emptyBatch,
        fixture.particleMaterials_, fixture.linearMaterials_, fixture.bondMaterials_, fixture.k_timeStep);
    fixture.checkResponse(2, false);
}
