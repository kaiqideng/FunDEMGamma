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

        SpatialGridStorage grid;
        grid.build(spheres, {-1, -1, -1}, {3, 1, 1});
        grid.upload(stream);
        launchUpdateParticleGridCellMapping(grid, spheres, stream);
        const int activeContactCount = launchSearchSphereSphereContacts(batch, spheres, grid, stream);
        if (activeContactCount != 0 || batch.contacts().device().size != 8)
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
    fixture.particleMaterials.upload(stream);
    fixture.bondMaterials.upload(stream);
    fixture.linearMaterials.upload(stream);
    fixture.nodeMaterials.upload(stream);
    fixture.spheres.upload(stream);
    fixture.levelSets.upload(stream);
    fixture.spherePairs.contacts().upload(stream);
    fixture.spherePairs.contactRanges().upload(stream);
    fixture.spherePairs.bonds().upload(stream);
    fixture.mixedPairs.contacts().upload(stream);
    fixture.mixedPairs.contactRanges().upload(stream);
    fixture.mixedPairs.bonds().upload(stream);
    fixture.levelSetPairs.contacts().upload(stream);
    fixture.levelSetPairs.nodeContactRanges().upload(stream);
    fixture.levelSetPairs.bonds().upload(stream);

    // These prepared contact rows stand in for the results of detection on this stream.
    const int sphereContactCount = fixture.spherePairs.downloadContactCount(stream);
    const int mixedContactCount = fixture.mixedPairs.downloadContactCount(stream);
    const int nodeContactCount = fixture.levelSetPairs.downloadContactCount(stream);
    fixture.spherePairs.contactRanges().host(1).setEndOffset(0);
    fixture.levelSetPairs.nodeContactRanges().host(fixture.k_nodeCount - 1).setEndOffset(0);
    const auto assemble = [&]
    {
        launchAssembleInteractionForces(fixture.spheres, fixture.spherePairs,
            fixture.particleMaterials, fixture.linearMaterials, fixture.bondMaterials, sphereContactCount, fixture.k_timeStep, stream);
        launchAssembleInteractionForces(fixture.spheres, fixture.levelSets, fixture.mixedPairs,
            fixture.particleMaterials, fixture.linearMaterials, fixture.bondMaterials, mixedContactCount, fixture.k_timeStep, stream);
        launchAssembleInteractionForces(fixture.levelSets, fixture.levelSetPairs,
            fixture.nodeMaterials, fixture.bondMaterials, nodeContactCount, fixture.k_timeStep, stream);
    };
    const auto download = [&]
    {
        fixture.spheres.download<PointMass::ForceField, RigidBody::TorqueField>(stream);
        fixture.levelSets.download<PointMass::ForceField, RigidBody::TorqueField>(stream);
        fixture.spherePairs.contacts().download(stream);
        fixture.mixedPairs.contacts().download(stream);
        fixture.levelSetPairs.contacts().download(stream);
        fixture.spherePairs.bonds().download(stream);
        fixture.mixedPairs.bonds().download(stream);
        fixture.levelSetPairs.bonds().download(stream);
    };
    assemble();
    download();
    fixture.checkResponse(1, true);
    launchClearParticleLoads(fixture.spheres, stream);
    launchClearParticleLoads(fixture.levelSets, stream);
    download();
    fixture.checkClearedLoads();
    assemble();
    download();
    fixture.checkResponse(2, false);

    SphereStorage collapsedSpheres(2);
    SphereRelatedInteractionStorage collapsedPair;
    test::setUpCoincidentBondAnchors(collapsedSpheres, collapsedPair, fixture.bondMaterials.host(0));
    collapsedSpheres.upload(stream);
    collapsedPair.bonds().upload(stream);
    launchAssembleInteractionForces(collapsedSpheres, collapsedPair,
        fixture.particleMaterials, fixture.linearMaterials, fixture.bondMaterials, 0, fixture.k_timeStep, stream);
    collapsedSpheres.download<PointMass::ForceField, RigidBody::TorqueField>(stream);
    test::checkCoincidentBondAnchorLoads(collapsedSpheres);

    for (bool coincidentCenters : {false, true})
    {
        for (const auto& rotation : {Quaternion::identity(), Quaternion{0.5, 0.5, 0.5, 0.5}})
        {
            SphereStorage spheres(4);
            SphereRelatedInteractionStorage interactions;
            test::setUpReversedCollapsedBonds(
                spheres, interactions, fixture.particleMaterials, fixture.bondMaterials.host(0), rotation, coincidentCenters);
            spheres.upload(stream);
            interactions.bonds().upload(stream);
            launchAssembleInteractionForces(spheres, interactions, fixture.particleMaterials, fixture.linearMaterials,
                fixture.bondMaterials, 0, fixture.k_timeStep, stream);
            spheres.download<PointMass::ForceField, RigidBody::TorqueField>(stream);
            test::checkReversedCollapsedBonds(spheres, rotation, coincidentCenters);
        }
    }

    SphereRelatedInteractionStorage emptyBatch;
    emptyBatch.upload(stream);
    launchAssembleInteractionForces(fixture.spheres, emptyBatch,
        fixture.particleMaterials, fixture.linearMaterials, fixture.bondMaterials, 0, fixture.k_timeStep, stream);
    download();
    fixture.checkResponse(2, false);
}
