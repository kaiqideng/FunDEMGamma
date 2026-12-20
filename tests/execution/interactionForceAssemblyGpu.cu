/// @file interactionForceAssemblyGpu.cu
#include "../CudaTestStream.h"
#include "InteractionForceAssemblyCases.h"
#include "execution/gpu/contactSearchKernel.h"
#include "execution/gpu/interactionForceAssemblyKernel.h"
#include "execution/gpu/updateParticleGridCellMappingKernel.h"

#include <stdexcept>

namespace
{
    void checkBondWithEmptyContactPrefix(cudaStream_t stream)
    {
        using namespace fundem;
        ParticleMaterialStorage particleMaterials(1);
        particleMaterials.host(0).setDensity(1);
        particleMaterials.host(0).setYoungModulus(8);
        SphereStorage spheres(2);
        spheres.host(0).setRadiusAndParticleMaterialIndex(particleMaterials, 0.25, 0);
        spheres.host(1).setRadiusAndParticleMaterialIndex(particleMaterials, 0.25, 0);
        spheres.host(1).setPosition({1, 0, 0});

        SphereRelatedInteractionStorage batch;
        BondMaterialStorage bondMaterials(1);
        Bond bond;
        bond.setReferenceLength(1);
        bond.setStiffness(4, 0, 0, 0);
        bond.setBondMaterialIndexAndCrossSectionArea(bondMaterials.host(0), 0, 0);
        bond.setParticlePair(spheres, {0.5, 0, 0}, -Vec3::unitX(), 0, 1);
        batch.bonds().add(bond);
        spheres.host(1).setPosition({2, 0, 0});
        bondMaterials.host(0).setYoungModulus(8);
        particleMaterials.upload(stream);
        bondMaterials.upload(stream);
        spheres.upload(stream);
        batch.build(spheres);
        batch.upload(stream);
        batch.contacts().ensureRowsDevice(8, stream);

        SpatialGridStorage sphereSpatialGrid;
        sphereSpatialGrid.build(spheres, {-1, -1, -1}, {3, 1, 1});
        sphereSpatialGrid.upload(stream);
        launchUpdateParticleGridCellMapping(sphereSpatialGrid, spheres, stream);
        const int activeContactCount = launchSearchSphereSphereContacts(batch, spheres, sphereSpatialGrid, stream);
        if (activeContactCount != 0 || batch.contacts().device().size_ != 8)
        {
            throw std::runtime_error("Expected zero detected contacts with eight retained device rows");
        }

        LinearContactMaterialStorage unusedContactMaterials;
        launchAssembleInteractionForces(spheres, batch, particleMaterials, unusedContactMaterials, bondMaterials,
                                       activeContactCount, 0, stream);
        spheres.download<PointMass::ForceField>(stream);
        if (!isNearlyEqual(spheres.host(0).force(), {4, 0, 0}) || !isNearlyEqual(spheres.host(1).force(), {-4, 0, 0}))
        {
            throw std::runtime_error("A batch with zero detected contacts must still assemble the bond force");
        }
    }
} // namespace

int main()
{
    using namespace fundem;
    test::CudaTestStream testStream;
    const auto stream = testStream.get();
    checkBondWithEmptyContactPrefix(stream);
    test::InteractionForceAssemblyCase fixture;
    fixture.particleMaterials_.upload(stream);
    fixture.bondMaterials_.upload(stream);
    fixture.linearMaterials_.upload(stream);
    fixture.nodeMaterials_.upload(stream);
    fixture.spheres_.upload(stream);
    fixture.levelSets_.upload(stream);
    fixture.spherePairs_.contacts().upload(stream);
    fixture.spherePairs_.contactRanges().upload(stream);
    fixture.spherePairs_.bonds().upload(stream);
    fixture.mixedPairs_.contacts().upload(stream);
    fixture.mixedPairs_.contactRanges().upload(stream);
    fixture.mixedPairs_.bonds().upload(stream);
    fixture.levelSetPairs_.contacts().upload(stream);
    fixture.levelSetPairs_.nodeContactRanges().upload(stream);
    fixture.levelSetPairs_.bonds().upload(stream);

    // These prepared contact rows stand in for the results of detection on this stream.
    const int sphereContactCount = fixture.spherePairs_.downloadContactCount(stream);
    const int mixedContactCount = fixture.mixedPairs_.downloadContactCount(stream);
    const int nodeContactCount = fixture.levelSetPairs_.downloadContactCount(stream);
    fixture.spherePairs_.contactRanges().host(1).setEndOffset(0);
    fixture.levelSetPairs_.nodeContactRanges().host(fixture.k_nodeCount - 1).setEndOffset(0);
    const auto assemble = [&]
    {
        launchAssembleInteractionForces(fixture.spheres_,
                                        fixture.spherePairs_,
                                        fixture.particleMaterials_,
                                        fixture.linearMaterials_,
                                        fixture.bondMaterials_,
                                        sphereContactCount,
                                        fixture.k_timeStep,
                                        stream);
        launchAssembleInteractionForces(fixture.spheres_,
                                        fixture.levelSets_,
                                        fixture.mixedPairs_,
                                        fixture.particleMaterials_,
                                        fixture.linearMaterials_,
                                        fixture.bondMaterials_,
                                        mixedContactCount,
                                        fixture.k_timeStep,
                                        stream);
        launchAssembleInteractionForces(fixture.levelSets_, fixture.levelSetPairs_,
            fixture.nodeMaterials_, fixture.bondMaterials_, nodeContactCount, fixture.k_timeStep, stream);
    };
    const auto download = [&]
    {
        fixture.spheres_.download<PointMass::ForceField, RigidBody::TorqueField>(stream);
        fixture.levelSets_.download<PointMass::ForceField, RigidBody::TorqueField>(stream);
        fixture.spherePairs_.contacts().download(stream);
        fixture.mixedPairs_.contacts().download(stream);
        fixture.levelSetPairs_.contacts().download(stream);
        fixture.spherePairs_.bonds().download(stream);
        fixture.mixedPairs_.bonds().download(stream);
        fixture.levelSetPairs_.bonds().download(stream);
    };
    assemble();
    download();
    fixture.checkResponse(1, true);
    launchClearParticleLoads(fixture.spheres_, stream);
    launchClearParticleLoads(fixture.levelSets_, stream);
    download();
    fixture.checkClearedLoads();
    assemble();
    download();
    fixture.checkResponse(2, false);

    SphereStorage collapsedSpheres(2);
    SphereRelatedInteractionStorage collapsedPair;
    test::setUpCoincidentBondAnchors(collapsedSpheres, collapsedPair, fixture.bondMaterials_.host(0));
    collapsedSpheres.upload(stream);
    collapsedPair.bonds().upload(stream);
    launchAssembleInteractionForces(collapsedSpheres, collapsedPair,
        fixture.particleMaterials_, fixture.linearMaterials_, fixture.bondMaterials_, 0, fixture.k_timeStep, stream);
    collapsedSpheres.download<PointMass::ForceField, RigidBody::TorqueField>(stream);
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
            spheres.upload(stream);
            interactions.bonds().upload(stream);
            launchAssembleInteractionForces(spheres, interactions, fixture.particleMaterials_, fixture.linearMaterials_,
                fixture.bondMaterials_, 0, fixture.k_timeStep, stream);
            spheres.download<PointMass::ForceField, RigidBody::TorqueField>(stream);
            test::checkReversedCollapsedBonds(spheres, rotation, coincidentCenters);
        }
    }

    SphereRelatedInteractionStorage emptyBatch;
    emptyBatch.upload(stream);
    launchAssembleInteractionForces(fixture.spheres_, emptyBatch,
        fixture.particleMaterials_, fixture.linearMaterials_, fixture.bondMaterials_, 0, fixture.k_timeStep, stream);
    download();
    fixture.checkResponse(2, false);
}
