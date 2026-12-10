/// @file interactionStorageCpu.cpp
#include "geometry/storage/GeometryStorage.h"
#include "geometry/types/GeometryInput.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace
{
    using namespace fundem;

    void require(bool success, const char* description)
    {
        if (!success)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }

    NeighborRange range(int count, int endOffset)
    {
        NeighborRange result;
        result.setCount(count);
        result.setEndOffset(endOffset);
        return result;
    }

    void addSphereContact(SphereRelatedInteractionStorage& batch, const Vec3& deformation)
    {
        SphereRelatedContact contact;
        contact.setParticleIndices(0, 1);
        contact.setSlidingSpringDeformation(deformation);
        batch.contacts().add(contact);
        batch.contactRanges().add(range(1, 1));
        SphereRelatedContactHistory history;
        history.capture(contact);
        batch.contactHistories().add(history);
        ContactHistoryRange historyRange;
        historyRange.setEndOffset(1);
        batch.contactHistoryRanges().add(historyRange);
    }

    void checkContactCounts()
    {
        SphereRelatedInteractionStorage sphereBatch;
        LevelSetInteractionStorage levelSetBatch;
        const auto& spheres = sphereBatch;
        const auto& levelSets = levelSetBatch;
        require(spheres.contactCount() == 0 && levelSets.contactCount() == 0, "empty contact ranges");

        // The search has scanned the ranges but has not populated the contact rows yet.
        sphereBatch.contactRanges().add(range(2, 2));
        sphereBatch.contactRanges().add(range(3, 5));
        sphereBatch.contactRanges().add(range(0, 5));
        levelSetBatch.particleNeighborRanges().add(range(7, 7));
        ContactHistoryRange previousRange;
        previousRange.setEndOffset(9);
        levelSetBatch.contactHistoryRanges().add(previousRange);
        levelSetBatch.nodeContactRanges().add(range(3, 3));
        levelSetBatch.nodeContactRanges().add(range(1, 4));
        levelSetBatch.nodeContactRanges().add(range(0, 4));
        require(spheres.contactCount() == 5 && levelSets.contactCount() == 4,
                "current contact total through the final empty master or node");
    }

    void checkSphereBatches()
    {
        SphereRelatedInteractionStorage sphereSphere;
        SphereRelatedInteractionStorage sphereLevelSet;
        addSphereContact(sphereSphere, Vec3::unitX());
        addSphereContact(sphereLevelSet, Vec3::unitY());
        SphereStorage spheresForBond(2);
        Bond sphereBond;
        sphereBond.setParticlePair(spheresForBond, {}, Vec3::unitX(), 0, 1);
        sphereBond.setBondMaterialIndexAndCrossSectionArea(BondMaterial{}, 0, 0);
        sphereSphere.bonds().add(sphereBond);
        sphereSphere.bonds().host<Bond::DamageFactorField>(0) = 0.25;

        sphereSphere.contacts().removeAt(0);
        sphereSphere.contactRanges().host(0) = range(0, 0);
        const SphereRelatedInteractionStorage& spheres = sphereSphere;
        const SphereRelatedInteractionStorage& mixed = sphereLevelSet;
        require(spheres.contacts().size() == 0 && spheres.contactRanges().host(0).count() == 0 &&
                mixed.contacts().size() == 1 && mixed.contactRanges().host(0).count() == 1,
                "independent sphere contact batches");
        require(spheres.contactHistoryRanges().host(0).endOffset() == 1 &&
                mixed.contactHistoryRanges().host(0).endOffset() == 1, "previous range ends survive a rebuild");
        SphereRelatedContact rebuilt;
        rebuilt.setParticleIndices(0, 1);
        require(spheres.contactHistories().host(0).tryRestore(rebuilt) &&
                rebuilt.slidingSpringDeformation() == Vec3::unitX() &&
                mixed.contactHistories().host(0).tryRestore(rebuilt) &&
                rebuilt.slidingSpringDeformation() == Vec3::unitY(), "same indices restore batch-specific springs");
        require(spheres.bonds().host(0).damageFactor() == 0.25 && mixed.bonds().size() == 0,
                "persistent damage belongs to its bond batch");

        rebuilt.setSlidingSpringDeformation(Vec3::unitZ());
        sphereSphere.contacts().add(rebuilt);
        sphereSphere.contactRanges().host(0) = range(1, 1);
        spheresForBond.resizeHost(3);
        sphereSphere.build(spheresForBond);
        require(spheres.contactHistoryRanges().size() == 3 && spheres.contactHistoryRanges().host(0).endOffset() == 1,
                "sphere build retains the original history range");
        for (std::size_t owner = 1; owner < 3; ++owner)
        {
            require(spheres.contactHistoryRanges().host(owner).endOffset() == 0 &&
                    spheres.contactRanges().host(owner).count() == 0 && spheres.contactRanges().host(owner).endOffset() == 1,
                    "new sphere owners inherit the active end and default-initialize history");
        }
        sphereSphere.captureContactHistory();
        require(spheres.contactHistoryRanges().host(1).endOffset() == 1 &&
                spheres.contactHistoryRanges().host(2).endOffset() == 1 &&
                spheres.contactHistories().host(0).slidingSpringDeformation() == Vec3::unitZ(),
                "sphere capture fills newly added history ranges from the active table");
    }

    void checkLevelSetOwners()
    {
        LevelSetInteractionStorage batch;
        LevelSetParticleNeighbor neighbor;
        neighbor.setNeighborParticleIndex(1);
        neighbor.setTotalContactArea(3);
        batch.particleNeighbors().add(neighbor);
        batch.particleNeighborRanges().add(range(1, 1));
        batch.particleNeighborRanges().add(range(0, 1));

        // Two nodes on particle 0 sample the same candidate. Only the second node makes contact.
        for (int nodeIndex = 0; nodeIndex < 3; ++nodeIndex)
        {
            GlobalSurfaceNode node;
            node.setIndices(nodeIndex, nodeIndex < 2 ? 0 : 1);
            batch.globalSurfaceNodes().add(node);
            batch.nodeContactRanges().add(range(nodeIndex == 1 ? 1 : 0, nodeIndex == 0 ? 0 : 1));
            ContactHistoryRange historyRange;
            historyRange.setEndOffset(nodeIndex == 0 ? 0 : 1);
            batch.contactHistoryRanges().add(historyRange);
        }
        LevelSetContact contact;
        contact.setParticleIndices(0, 1);
        contact.setGlobalSurfaceNodeIndex(1);
        batch.contacts().add(contact);
        LevelSetContactHistory history;
        history.capture(contact);
        batch.contactHistories().add(history);
        LevelSetParticleStorage levelSets(2);
        Bond bond;
        bond.setParticlePair(levelSets, {}, Vec3::unitX(), 0, 1);
        bond.setBondMaterialIndexAndCrossSectionArea(BondMaterial{}, 0, 0);
        batch.bonds().add(bond);

        const LevelSetInteractionStorage& stored = batch;
        const auto& nodeContact = stored.contacts().host(0);
        const int nodeIndex = nodeContact.globalSurfaceNodeIndex();
        const int owner = stored.globalSurfaceNodes().host(nodeIndex).ownerParticleIndex();
        const auto& candidateRange = stored.particleNeighborRanges().host(owner);
        const auto& candidate = stored.particleNeighbors().host(candidateRange.beginOffset());
        require(stored.particleNeighborRanges().size() == 2 && stored.nodeContactRanges().size() == 3 &&
                stored.globalSurfaceNodes().host(0).ownerParticleIndex() == owner && owner == 0 &&
                candidateRange.count() == 1 && candidate.neighborParticleIndex() == nodeContact.slaveParticleIndex(),
                "particle-owned candidate shared by both sample nodes");
        require(stored.nodeContactRanges().host(0).count() == 0 &&
                stored.nodeContactRanges().host(nodeIndex).count() == 1 &&
                stored.contactHistoryRanges().host(nodeIndex).endOffset() == 1 &&
                stored.contactHistories().host(0).slaveParticleIndex() == 1 && stored.bonds().size() == 1,
                "node-owned contacts and history");

        GeometryInput shape;
        shape.setGrid({}, {2, 2, 2}, 1);
        shape.setSignedDistances(std::vector<SignedDistance>(8));
        SurfaceNode node;
        node.setArea(1);
        shape.setSurfaceNodes({node, node});
        GeometryStorage geometries;
        const int geometryIndex = geometries.add(shape);
        levelSets.resizeHost(3);
        for (std::size_t particleIndex = 0; particleIndex < levelSets.size(); ++particleIndex)
        {
            levelSets.host<LevelSetParticle::GeometryIndexField>(particleIndex) = geometryIndex;
        }
        batch.build(levelSets, geometries);
        require(stored.contactHistoryRanges().size() == 6 && stored.contactHistoryRanges().host(0).endOffset() == 0 &&
                stored.contactHistoryRanges().host(1).endOffset() == 1 && stored.contactHistoryRanges().host(2).endOffset() == 1 &&
                stored.particleNeighborRanges().host(2).count() == 0 && stored.particleNeighborRanges().host(2).endOffset() == 0,
                "level-set build retains existing node histories and appends an empty particle neighbor range");
        for (std::size_t nodeIndex = 3; nodeIndex < 6; ++nodeIndex)
        {
            require(stored.contactHistoryRanges().host(nodeIndex).endOffset() == 0 &&
                    stored.nodeContactRanges().host(nodeIndex).count() == 0 &&
                    stored.nodeContactRanges().host(nodeIndex).endOffset() == 1,
                    "new surface nodes inherit the active end and default-initialize history");
        }
        batch.contacts().host(0).setTangentialSpringDeformation(Vec3::unitY());
        batch.captureContactHistory();
        require(stored.contactHistories().size() == 1 &&
                stored.contactHistories().host(0).tangentialSpringDeformation() == Vec3::unitY(),
                "level-set capture copies the active contact state");
        for (std::size_t nodeIndex = 3; nodeIndex < 6; ++nodeIndex)
        {
            require(stored.contactHistoryRanges().host(nodeIndex).endOffset() == 1,
                    "level-set capture fills newly added history ranges from the active table");
        }
    }

}

int main()
{
    checkContactCounts();
    checkSphereBatches();
    checkLevelSetOwners();
}
