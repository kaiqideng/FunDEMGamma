/// @file contactSearchCpu.cpp
#include "execution/cpu/contactSearch.h"
#include "execution/cpu/updateParticleSpatialGridCellMapping.h"
#include "geometry/storage/GeometryStorage.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/LevelSetParticleSurfaceNodeNeighborStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "interaction/storage/SphereRelatedVerletStorage.h"
#include "spatialGrid/storage/SpatialGridStorage.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
    using namespace fundem;
    using Pair = std::pair<int, int>;

    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    /// Checks the unassigned indices and zero reference centers of newly exposed host cache rows.
    void checkNeighborCacheDefaults()
    {
        SphereRelatedVerletStorage sphereNeighbors;
        sphereNeighbors.reset(1, 1);
        require(sphereNeighbors.masterReferencePositions().host(0) == Vec3{} &&
                    sphereNeighbors.slaveReferencePositions().host(0) == Vec3{},
                "CPU neighbor reference position defaults");
        LevelSetParticleSurfaceNodeNeighborStorage nodeNeighbors;
        for (auto* indices : {&sphereNeighbors.slaveParticleIndices(), &nodeNeighbors.activeGlobalSurfaceNodeIndices(),
                              &nodeNeighbors.particleNeighborRowIndices()})
        {
            indices->add(7);
            indices->resizeHost(2);
            require(indices->host(0) == 7 && indices->host(1) == -1, "CPU neighbor index growth");
        }
    }

    void addSphere(SphereStorage& spheres, const Vec3& position, Real radius, Real inverseMass)
    {
        const auto index = spheres.size();
        spheres.resizeHost(index + 1);
        spheres.host(index).setPosition(position);
        spheres.host<Sphere::RadiusField>(index) = radius;
        spheres.host<PointMass::InverseMassField>(index) = inverseMass;
    }

    void addLevelSet(LevelSetParticleStorage& particles, const Vec3& position, int geometryIndex, Real inverseMass)
    {
        const auto index = particles.size();
        particles.resizeHost(index + 1);
        particles.host(index).setPosition(position);
        particles.host<LevelSetParticle::GeometryIndexField>(index) = geometryIndex;
        particles.host<PointMass::InverseMassField>(index) = inverseMass;
    }

    /// Compares the solver's direct and buffered sphere searches against an all-pairs reference.
    void checkSpherePairs(Real particleVerletSkin)
    {
        SphereStorage spheres;
        for (int sphereIndex = 0; sphereIndex < 387; ++sphereIndex)
        {
            const Vec3 position{(sphereIndex % 17) * 0.375, (sphereIndex / 17 % 7) * 0.375, (sphereIndex / 119) * 0.375};
            addSphere(spheres, position, sphereIndex % 31 == 0 ? 1.125 : (sphereIndex % 2 == 0 ? 0.25 : 0.125), sphereIndex % 13 == 0 ? 0 : 1);
        }
        SpatialGridStorage sphereSpatialGrid;
        // Deliberately place a few spheres beyond the grid boundaries.
        sphereSpatialGrid.build(spheres, {0.25, 0, 0}, {6, 2, 1});
        SphereRelatedInteractionStorage batch;
        batch.build(spheres);
        SphereRelatedVerletStorage neighbors;
        neighbors.reset(spheres.size());
        for (int step = 0; step < 3; ++step)
        {
            if (step == 1)
            {
                spheres.host(0).setPosition({20, 2, 1});
                spheres.host(34).setPosition(spheres.host(1).position());
            }
            else if (step == 2)
            {
                // A coincident pair becomes a contact before the next candidate rebuild.
                spheres.host(34).setPosition(spheres.host(1).position() + Vec3{0.0625, 0, 0});
            }
            const int count = launchSearchSphereSphereContacts(
                batch, neighbors, sphereSpatialGrid, spheres, {}, {}, particleVerletSkin);
            require(neighbors.hasValidNeighbors() == (particleVerletSkin > 0), "unexpected sphere cache state");
            if (particleVerletSkin > 0 && step == 2)
            {
                require(neighbors.masterReferencePositions().host(34) == spheres.host(1).position(),
                        "sphere cache rebuilt before its skin was exhausted");
            }
            std::map<Pair, Real> expected;
            for (int sphereIndex = 0; sphereIndex < static_cast<int>(spheres.size()); ++sphereIndex)
            {
                const auto& first = spheres.host(sphereIndex);
                for (int otherSphereIndex = sphereIndex + 1; otherSphereIndex < static_cast<int>(spheres.size()); ++otherSphereIndex)
                {
                    const auto& second = spheres.host(otherSphereIndex);
                    const Real separation = distance(first.position(), second.position());
                    const Real overlap = first.radius() + second.radius() - separation;
                    if (separation == 0 || overlap < 0 || (first.inverseMass() == 0 && second.inverseMass() == 0))
                    {
                        continue;
                    }
                    const bool reversed = first.inverseMass() == 0 ||
                        (second.inverseMass() != 0 && second.radius() < first.radius());
                    expected.emplace(reversed ? Pair{otherSphereIndex, sphereIndex} : Pair{sphereIndex, otherSphereIndex}, overlap);
                }
            }
            require(count == static_cast<int>(expected.size()) && count == batch.contactCount(), "all-pair sphere count");
            int previousEnd = 0;
            for (int owner = 0; owner < static_cast<int>(spheres.size()); ++owner)
            {
                const auto& range = batch.contactRanges().host(owner);
                require(range.beginOffset() == previousEnd, "discontinuous sphere range");
                previousEnd = range.endOffset();
                for (int row = range.beginOffset(); row < range.endOffset(); ++row)
                {
                    const auto& contact = batch.contacts().host(row);
                    const auto match = expected.find({owner, contact.slaveParticleIndex()});
                    require(contact.masterParticleIndex() == owner && match != expected.end(), "unexpected sphere pair");
                    require(isNearlyEqual(contact.overlap(), match->second), "sphere overlap");
                    expected.erase(match);
                }
            }
            require(expected.empty() && previousEnd == count, "missing sphere pair");
        }
    }

    void checkEmptyBatches()
    {
        GeometryStorage geometries;
        SphereStorage spheres;
        LevelSetParticleStorage particles;
        SpatialGridStorage sphereSpatialGrid, levelSetParticleSpatialGrid;
        sphereSpatialGrid.build(spheres, {}, {1, 1, 1});
        levelSetParticleSpatialGrid.build(particles, geometries, {}, {1, 1, 1});
        launchUpdateParticleSpatialGridCellMapping(sphereSpatialGrid, spheres);
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles);
        SphereRelatedInteractionStorage sphereBatch;
        LevelSetInteractionStorage levelSetBatch;
        sphereBatch.build(spheres);
        levelSetBatch.build(particles, geometries);
        require(launchSearchSphereSphereContacts(sphereBatch, spheres, sphereSpatialGrid) == 0 &&
                    launchSearchSphereLevelSetContacts(
                        sphereBatch, spheres, particles, geometries, levelSetParticleSpatialGrid) == 0 &&
                    launchSearchLevelSetLevelSetContacts(
                        levelSetBatch, particles, geometries, levelSetParticleSpatialGrid) == 0,
                "empty searches");
        sphereBatch.captureContactHistory();
        levelSetBatch.captureContactHistory();
    }

    void checkHistoryAcrossSpatialGridLevels()
    {
        SphereStorage spheres;
        addSphere(spheres, {}, 1.5, 1);
        addSphere(spheres, {1.8, 0, 0}, 0.5, 1);
        SpatialGridStorage sphereSpatialGrid;
        SphereRelatedInteractionStorage batch;
        for (int step = 0; step < 3; ++step)
        {
            if (step == 1)
            {
                addSphere(spheres, {10, 0, 0}, 0.25, 1);
            }
            else if (step == 2)
            {
                // Retain the third owner and enlarge its radius to return to the original single size band.
                spheres.host<Sphere::RadiusField>(2) = 0.5;
            }
            sphereSpatialGrid.build(spheres, {-3, -3, -3}, {13, 3, 3});
            require(sphereSpatialGrid.gridLevelCount() == (step == 1 ? 2 : 1), "grid repartition fixture");
            batch.build(spheres);
            launchUpdateParticleSpatialGridCellMapping(sphereSpatialGrid, spheres);
            require(launchSearchSphereSphereContacts(batch, spheres, sphereSpatialGrid) == 1,
                    "missing persistent sphere contact");
            auto& contact = batch.contacts().host(0);
            require(contact.masterParticleIndex() == 1 && contact.slaveParticleIndex() == 0, "reversed sphere history");
            if (step > 0)
            {
                require(contact.slidingSpringDeformation() == Vec3::unitY() &&
                        contact.rollingSpringDeformation() == Vec3::unitZ() &&
                        contact.torsionalSpringDeformation() == Vec3::unitX(), "lost sphere spring history");
                require(contact.force() == Vec3::zero(), "restored stale contact force");
            }
            contact.setSlidingSpringDeformation(Vec3::unitY());
            contact.setRollingSpringDeformation(Vec3::unitZ());
            contact.setTorsionalSpringDeformation(Vec3::unitX());
            contact.setForce(Vec3::one());
            batch.captureContactHistory();
        }
    }

    SurfaceNode makeNode(const Vec3& position, Real area)
    {
        SurfaceNode node;
        node.setLocalPosition(position);
        node.setArea(area);
        return node;
    }

    int addShape(GeometryStorage& geometries, bool capsule, Real halfWidth)
    {
        GeometryInput shape;
        constexpr Real k_sdfGridSpacing = 0.125;
        const int halfCount = capsule ? 16 : static_cast<int>(halfWidth / k_sdfGridSpacing) + 1;
        const Real lower = -halfCount * k_sdfGridSpacing;
        const int count = 2 * halfCount + 1;
        shape.setGrid({lower, lower, lower}, {count, count, count}, k_sdfGridSpacing);
        std::vector<Real> samples;
        for (int z = -halfCount; z <= halfCount; ++z)
        {
            for (int y = -halfCount; y <= halfCount; ++y)
            {
                for (int x = -halfCount; x <= halfCount; ++x)
                {
                    const Vec3 samplePosition{k_sdfGridSpacing * x, k_sdfGridSpacing * y, k_sdfGridSpacing * z};
                    const Vec3 cubeOffset{std::abs(samplePosition.x) - halfWidth, std::abs(samplePosition.y) - halfWidth, std::abs(samplePosition.z) - halfWidth};
                    const Real distanceValue = capsule ? norm(Vec3{std::max(0., std::abs(samplePosition.x) - 1), samplePosition.y, samplePosition.z}) - 0.625 :
                        norm(Vec3{std::max(0., cubeOffset.x), std::max(0., cubeOffset.y), std::max(0., cubeOffset.z)}) +
                        std::min(0., std::max({cubeOffset.x, cubeOffset.y, cubeOffset.z}));
                    samples.push_back(distanceValue);
                }
            }
        }
        shape.setSignedDistances(std::move(samples));
        std::vector<SurfaceNode> nodes;
        if (capsule)
        {
            // The distance field reaches the tips at x = +/-1.625 beyond the radius of these surface samples.
            nodes.push_back(makeNode({1.375, 0.5, 0}, 1));
            nodes.push_back(makeNode({-1.375, 0.5, 0}, 1));
        }
        else
        {
            for (int z : {-1, 1})
            {
                for (int y : {-1, 1})
                {
                    for (int x : {-1, 1})
                    {
                        nodes.push_back(makeNode({x * halfWidth, y * halfWidth, z * halfWidth},
                                                 static_cast<Real>(nodes.size() + 1)));
                    }
                }
            }
        }
        shape.setSurfaceNodes(std::move(nodes));
        return geometries.add(shape);
    }

    void checkSphereCapsule(const GeometryStorage& shapes, int capsule)
    {
        LevelSetParticleStorage capsules;
        SphereStorage spheres;
        for (int capsuleIndex = 0; capsuleIndex < 40; ++capsuleIndex)
        {
            const Vec3 center{8.0 * capsuleIndex, 0, 0};
            addLevelSet(capsules, center, capsule, capsuleIndex % 2 == 0 ? 1 : 0);
            capsules.host(capsuleIndex).setOrientation({0.5, 0.5, 0.5, 0.5}); // Local x points along world y.
            addSphere(spheres, center + Vec3{0, 1.875, 0}, 0.3125, 1);
            addSphere(spheres, center - Vec3{0, 1.875, 0}, 0.3125, 0);
            addSphere(spheres, center + Vec3{0, 2.25, 0}, 0.3125, 1);
        }
        SpatialGridStorage levelSetParticleSpatialGrid;
        levelSetParticleSpatialGrid.build(capsules, shapes, {-2, -2, -1}, {320, 2, 1});
        SphereRelatedInteractionStorage batch;
        batch.build(spheres);
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, capsules);
        const int count =
            launchSearchSphereLevelSetContacts(batch, spheres, capsules, shapes, levelSetParticleSpatialGrid);
        std::map<Pair, Real> expected;
        for (int sphereIndex = 0; sphereIndex < static_cast<int>(spheres.size()); ++sphereIndex)
        {
            const auto& sphere = spheres.host(sphereIndex);
            for (int capsuleIndex = 0; capsuleIndex < static_cast<int>(capsules.size()); ++capsuleIndex)
            {
                const auto& body = capsules.host(capsuleIndex);
                if (sphere.inverseMass() == 0 && body.inverseMass() == 0)
                {
                    continue;
                }
                const Vec3 sphereOffset = sphere.position() - body.position();
                const Real separation = norm(Vec3{sphereOffset.x, std::max(0., std::abs(sphereOffset.y) - 1), sphereOffset.z}) - 0.625;
                if (separation <= sphere.radius())
                {
                    expected.emplace(Pair{sphereIndex, capsuleIndex}, sphere.radius() - separation);
                }
            }
        }
        require(count == 60 && count == static_cast<int>(expected.size()), "capsule tip count");
        for (int row = 0; row < count; ++row)
        {
            const auto& contact = batch.contacts().host(row);
            const Pair pair{contact.masterParticleIndex(), contact.slaveParticleIndex()};
            const auto hit = expected.find(pair);
            require(hit != expected.end() && isNearlyEqual(hit->second, contact.overlap()) && hit->second == 0.0625,
                    "missing or repeated contact at unsampled capsule tip");
            expected.erase(hit);
        }
    }

    void checkCubeCorners(const GeometryStorage& shapes, int smallCube, int cube)
    {
        LevelSetParticleStorage particles;
        constexpr int k_groups = 100;
        for (int group = 0; group < k_groups; ++group)
        {
            const Vec3 center{8.0 * group, 0, 0};
            addLevelSet(particles, center, cube, 0);
            addLevelSet(particles, center + Vec3{1.125, 0.875, 0.875}, smallCube, 0.25);
            addLevelSet(particles, center, cube, 0);
        }
        SpatialGridStorage levelSetParticleSpatialGrid;
        levelSetParticleSpatialGrid.build(particles, shapes, {-2, -2, -2}, {8.0 * k_groups, 2, 2});
        // Enumerate all slave cubes directly, including contacts exactly on a face, edge or corner.
        std::map<Pair, Real> allNodePairs;
        for (int master = 1; master < static_cast<int>(particles.size()); master += 3)
        {
            for (int local = 0; local < 8; ++local)
            {
                const Vec3 point = particles.host(master).position() + shapes.surfaceNode(smallCube, local).localPosition();
                for (int slave = 0; slave < static_cast<int>(particles.size()); ++slave)
                {
                    const auto& body = particles.host(slave);
                    if (body.inverseMass() > 0 && slave <= master)
                    {
                        continue;
                    }
                    const Vec3 relative = point - body.position();
                    const Real halfWidth = body.inverseMass() == 0 ? 1 : 0.125;
                    const Real penetration = halfWidth - std::max({std::abs(relative.x), std::abs(relative.y), std::abs(relative.z)});
                    if (penetration >= 0)
                    {
                        allNodePairs.emplace(Pair{master * 8 + local, slave}, penetration);
                    }
                }
            }
        }
        LevelSetInteractionStorage batch;
        batch.build(particles, shapes);
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles);
        for (int step = 0; step < 2; ++step)
        {
            const int count =
                launchSearchLevelSetLevelSetContacts(batch, particles, shapes, levelSetParticleSpatialGrid);
            auto expected = allNodePairs;
            require(count == 8 * k_groups && count == static_cast<int>(expected.size()) && batch.contactCount() == count,
                    "cube face node count");
            int previousEnd = 0;
            for (int group = 0; group < k_groups; ++group)
            {
                const int master = 3 * group + 1;
                const auto& candidates = batch.particleNeighborRanges().host(master);
                require(candidates.count() == 2, "expected two slave cubes");
                for (int row = candidates.beginOffset(); row < candidates.endOffset(); ++row)
                {
                    const auto& neighbor = batch.particleNeighbors().host(row);
                    require(neighbor.totalContactArea() == 16 && neighbor.totalPenetratingNodeArea() == 0,
                            "touching area must be retained and excluded from the penetrating area");
                }
                for (int local = 0; local < 8; ++local)
                {
                    const int global = master * 8 + local;
                    const auto& range = batch.nodeContactRanges().host(global);
                    require(range.count() == (local % 2 == 0 ? 2 : 0) && range.beginOffset() == previousEnd,
                            "node range, including upper cube corner");
                    previousEnd = range.endOffset();
                    for (int row = range.beginOffset(); row < range.endOffset(); ++row)
                    {
                        auto& contact = batch.contacts().host(row);
                        const int slave = contact.slaveParticleIndex();
                        const auto match = expected.find({global, slave});
                        require(match != expected.end() && match->second == contact.overlap(), "all-pair nodal contact");
                        expected.erase(match);
                        const Vec3 spring{static_cast<Real>(global), static_cast<Real>(slave), 2};
                        require(contact.masterParticleIndex() == master && contact.globalSurfaceNodeIndex() == global &&
                                contact.overlap() == 0 && contact.area() == local + 1 &&
                                contact.effectiveMass() == 0, "touching node must retain its area with zero effective mass");
                        require(contact.tangentialSpringDeformation() == (step == 0 ? Vec3{} : spring),
                                "nodal history keyed by global node and slave");
                        contact.setTangentialSpringDeformation(spring);
                    }
                }
            }
            require(previousEnd == count && expected.empty(), "missing nodal contact");
            batch.captureContactHistory();
        }
    }
}

int main()
{
    using namespace fundem;
    GeometryStorage shapes;
    const int capsule = addShape(shapes, true, 0);
    const int cube = addShape(shapes, false, 1);
    const int smallCube = addShape(shapes, false, 0.125);
    checkNeighborCacheDefaults();
    checkSpherePairs(0);
    checkSpherePairs(0.25);
    checkSphereCapsule(shapes, capsule);
    checkCubeCorners(shapes, smallCube, cube);
    checkEmptyBatches();
    checkHistoryAcrossSpatialGridLevels();
}
