/// @file contactSearchGpu.cu
#include "../CudaTestStream.h"
#include "execution/cpu/contactSearch.h"
#include "execution/cpu/interactionForceAssembly.h"
#include "execution/cpu/updateParticleSpatialGridCellMapping.h"
#include "execution/gpu/contactSearchKernel.h"
#include "execution/gpu/interactionForceAssemblyKernel.h"
#include "execution/gpu/updateParticleSpatialGridCellMappingKernel.h"
#include "execution/sharedCore/contactDetection.h"
#include "geometry/storage/GeometryStorage.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/LevelSetParticleSurfaceNodeNeighborStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "interaction/storage/SphereRelatedVerletStorage.h"
#include "spatialGrid/storage/SpatialGridStorage.h"

#include <algorithm>
#include <map>
#include <set>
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

    /// Checks the actual sphere and surface-node cache defaults as device rows grow.
    void checkNeighborCacheDefaults(cudaStream_t stream)
    {
        SphereRelatedVerletStorage sphereNeighbors;
        sphereNeighbors.reset(1, 1);
        LevelSetParticleSurfaceNodeNeighborStorage nodeNeighbors;
        for (auto* indices : {&sphereNeighbors.slaveParticleIndices(), &nodeNeighbors.activeGlobalSurfaceNodeIndices(),
                              &nodeNeighbors.particleNeighborRowIndices()})
        {
            indices->add(7);
            indices->upload(stream);
            indices->resizeRowsDevice(2, stream);
            indices->download(stream);
            require(indices->host(0) == 7 && indices->host(1) == -1, "GPU neighbor index growth");
        }
        const Vec3 referencePosition{1, 2, 3};
        for (auto* positions :
             {&sphereNeighbors.masterReferencePositions(), &sphereNeighbors.slaveReferencePositions()})
        {
            positions->host(0) = referencePosition;
            positions->upload(stream);
            positions->resizeRowsDevice(2, stream);
            positions->download(stream);
            require(positions->host(0) == referencePosition && positions->host(1) == Vec3{},
                    "GPU neighbor reference position growth");
        }
    }

    void setSphere(SphereStorage& spheres, const Vec3& position, int row, Real radius, Real inverseMass)
    {
        spheres.host(row).setPosition(position);
        spheres.host<Sphere::RadiusField>(row) = radius;
        spheres.host<PointMass::InverseMassField>(row) = inverseMass;
    }

    void checkObliqueTangencyForces(bool useDevice, Real radialCompression, cudaStream_t stream)
    {
        ParticleMaterialStorage particleMaterials(1);
        particleMaterials.host(0).setDensity(1);
        particleMaterials.host(0).setYoungModulus(1000);
        LinearContactMaterialStorage contactMaterials(1);
        auto& material = contactMaterials.host(0);
        material.setParticleMaterialIndices(particleMaterials, 0, 0);
        material.setStiffnessEnabled(true);
        material.setDashpotDampingEnabled(true);
        material.setNormalStiffness(1000);
        material.setNormalDampingCoefficient(10);

        // Approaching at 1 m/s activates 10 N of normal damping only for positive overlap.
        const int expectedCount = radialCompression < 0 ? 0 : 1;
        const Vec3 separation{0.237, 0.029, 0.009};
        const Vec3 normal = normalizedOrZero(separation);
        constexpr Real k_radius = 0.11946861512547971;
        SphereStorage spheres(2);
        for (int row = 0; row < 2; ++row)
        {
            spheres.host(row).setRadiusAndParticleMaterialIndex(particleMaterials, k_radius, 0);
        }
        spheres.host(0).setPosition(separation - radialCompression * normal);
        spheres.host(0).setVelocity(-normal);
        SpatialGridStorage sphereSpatialGrid;
        sphereSpatialGrid.build(spheres, {-1, -1, -1}, {1, 1, 1});
        SphereRelatedInteractionStorage batch;
        BondMaterialStorage bondMaterials;
        if (useDevice)
        {
            spheres.upload(stream);
            particleMaterials.upload(stream);
            contactMaterials.upload(stream);
            batch.build(spheres);
            batch.upload(stream);
            sphereSpatialGrid.upload(stream);
            launchUpdateParticleSpatialGridCellMapping(sphereSpatialGrid, spheres, stream);
            const int count = launchSearchSphereSphereContacts(batch, spheres, sphereSpatialGrid, stream);
            require(count == expectedCount, "GPU contact count near tangency");
            if (count == 0)
            {
                return;
            }
            launchAssembleInteractionForces(spheres, batch, particleMaterials, contactMaterials, bondMaterials, 0.01, stream);
            spheres.download<PointMass::ForceField>(stream);
            batch.contacts().download(stream);
        }
        else
        {
            batch.build(spheres);
            launchUpdateParticleSpatialGridCellMapping(sphereSpatialGrid, spheres);
            const int count = launchSearchSphereSphereContacts(batch, spheres, sphereSpatialGrid);
            require(count == expectedCount, "CPU contact count near tangency");
            if (count == 0)
            {
                return;
            }
            launchAssembleInteractionForces(spheres, batch, particleMaterials, contactMaterials, bondMaterials, 0.01);
        }
        const auto& contact = batch.contacts().host(0);
        if (radialCompression == 0)
        {
            require(contact.overlap() == 0 && contact.normalForceMagnitude() == 0 &&
                    spheres.host(0).force() == Vec3{} && spheres.host(1).force() == Vec3{},
                    "roundoff at tangency produced a damping force");
        }
        else
        {
            const Real expectedForce = 10 + 1000 * radialCompression;
            require(contact.overlap() > 0 && isNearlyEqual(contact.overlap(), radialCompression) &&
                    isNearlyEqual(contact.normalForceMagnitude(), expectedForce) &&
                    isNearlyEqual(spheres.host(0).force(), expectedForce * normal) &&
                    isNearlyEqual(spheres.host(1).force(), -expectedForce * normal),
                    "genuine overlap lost its spring or damping force");
        }
    }

    void checkSpatialCellBoundary(Real masterX, Real slaveX, cudaStream_t stream)
    {
        constexpr Real k_radius = 0.1;
        const Vec3 masterPosition{masterX, 0.5, 0.5};
        const Vec3 slavePosition{slaveX, 0.5, 0.5};
        Vec3 point{}, normal{};
        Real overlap{}, effectiveRadius{};
        require(detectSphereSphereContact(point, normal, overlap, effectiveRadius, masterPosition, slavePosition,
                                          k_radius, k_radius), "shared narrow phase accepts boundary contact");
        SphereStorage spheres(2);
        setSphere(spheres, masterPosition, 0, k_radius, 1);
        setSphere(spheres, slavePosition, 1, k_radius, 1);
        spheres.upload(stream);
        SpatialGridStorage sphereSpatialGrid;
        constexpr Real k_lowerX = -0.5;
        sphereSpatialGrid.build(spheres, {k_lowerX, 0, 0}, {0.5, 1, 1});
        const Real inverseSpatialCellSize = sphereSpatialGrid.gridLevel(0).inverseCellSize_.x;
        const Real reach = 2 * k_radius;
        const Real searchBound = (masterX - k_lowerX) + (slaveX > masterX ? reach : -reach);
        // Without outward rounding the tangent slave falls one cell outside the search interval.
        const int searchBoundSpatialCellX = static_cast<int>(searchBound * inverseSpatialCellSize);
        const int slaveSpatialCellX = static_cast<int>((slaveX - k_lowerX) * inverseSpatialCellSize);
        require(slaveX > masterX ? searchBoundSpatialCellX < slaveSpatialCellX
                                 : searchBoundSpatialCellX > slaveSpatialCellX,
                "tangent fixture must cross the unpadded search bound");
        sphereSpatialGrid.upload(stream);
        launchUpdateParticleSpatialGridCellMapping(sphereSpatialGrid, spheres, stream);
        SphereRelatedInteractionStorage batch;
        batch.build(spheres);
        batch.upload(stream);
        require(launchSearchSphereSphereContacts(batch, spheres, sphereSpatialGrid, stream) == 1,
                "cell boundary lost touching pair");
        batch.contacts().download(stream);
        const auto& contact = batch.contacts().host(0);
        require(contact.masterParticleIndex() == 0 && contact.slaveParticleIndex() == 1 &&
                isNearlyEqual(contact.overlap(), overlap) && isNearlyEqual(contact.normal(), normal) &&
                isNearlyEqual(contact.point(), point) && isNearlyEqual(contact.effectiveRadius(), effectiveRadius),
                "cell boundary changed touching contact");
    }

    void
    checkWideSpatialGridContacts(const Vec3& upper, int fineSpatialCellCountY, int backgroundCount, cudaStream_t stream)
    {
        // Place a touching pair on opposite sides of an actual grid face, including when the axis is capped.
        const Real spatialCellWidth = upper.y / fineSpatialCellCountY;
        const Vec3 position{upper.x * 0.5, upper.y - 6 * spatialCellWidth - 0.00035, upper.z - 0.0065};
        SphereStorage spheres(3 + backgroundCount);
        setSphere(spheres, position, 0, 0.0005, 1);
        setSphere(spheres, position + Vec3{0, 0.0009, 0}, 1, 0.0005, 1);
        setSphere(spheres, position - Vec3{0, 0.03, 0}, 2, 0.032, 1);
        for (int row = 3; row < 3 + backgroundCount; ++row)
        {
            setSphere(spheres, {position.x, 0.03 * row, 0.04}, row, 0.0005, 1);
        }

        SpatialGridStorage sphereSpatialGrid;
        sphereSpatialGrid.build(spheres, {}, upper);
        const auto& fineLevel = sphereSpatialGrid.gridLevel(0);
        require(fineLevel.cellCountsPerAxis_[1] == fineSpatialCellCountY, "unexpected fine grid width");
        const int firstY = clampSpatialGridCoordinate(position.y * fineLevel.inverseCellSize_.y, fineSpatialCellCountY);
        const int secondY = clampSpatialGridCoordinate(spheres.host(1).position().y * fineLevel.inverseCellSize_.y,
                                                       fineSpatialCellCountY);
        require(firstY + 1 == secondY, "sphere centers must straddle the fine grid face");

        const auto checkPairs = [](const SphereRelatedInteractionStorage& batch, int count)
        {
            std::set<Pair> expected{{0, 1}, {0, 2}, {1, 2}};
            require(count == 3, "wide grid contact count");
            for (int row = 0; row < count; ++row)
            {
                const auto& contact = batch.contacts().host(row);
                require(contact.overlap() > 0 && expected.erase({contact.masterParticleIndex(), contact.slaveParticleIndex()}) == 1,
                        "missing, duplicate or reversed wide grid contact");
            }
        };
        SphereRelatedInteractionStorage hostBatch;
        hostBatch.build(spheres);
        launchUpdateParticleSpatialGridCellMapping(sphereSpatialGrid, spheres);
        checkPairs(hostBatch, launchSearchSphereSphereContacts(hostBatch, spheres, sphereSpatialGrid));

        spheres.upload(stream);
        sphereSpatialGrid.upload(stream);
        launchUpdateParticleSpatialGridCellMapping(sphereSpatialGrid, spheres, stream);
        SphereRelatedInteractionStorage deviceBatch;
        deviceBatch.build(spheres);
        deviceBatch.upload(stream);
        const int count = launchSearchSphereSphereContacts(deviceBatch, spheres, sphereSpatialGrid, stream);
        deviceBatch.contacts().download(stream);
        checkPairs(deviceBatch, count);
    }

    void checkSpheres(cudaStream_t stream)
    {
        SphereStorage spheres(268);
        for (int sphereIndex = 0; sphereIndex < static_cast<int>(spheres.size()); ++sphereIndex)
        {
            setSphere(spheres, {10.0 + sphereIndex % 20, 3.0 + sphereIndex / 20, 0}, sphereIndex, 0.0625, 1);
        }
        setSphere(spheres, {-0.75, 0, 0}, 0, 1, 0);
        setSphere(spheres, {-0.125, 0, 0}, 1, 0.25, 0.5);
        setSphere(spheres, {1, 0, 0}, 2, 1.5, 1);
        setSphere(spheres, {1.75, 0, 0}, 3, 0.125, 1);
        setSphere(spheres, {6, 0, 0}, 4, 0.125, 1);
        setSphere(spheres, {-1.25, 0, 0}, 5, 0.25, 0);
        setSphere(spheres, {0.25, 0, 0}, 6, 0.125, 1);
        setSphere(spheres, {0.5, 0, 0}, 7, 0.125, 1);
        setSphere(spheres, {0.25, 0, 0}, 8, 0.125, 1);
        setSphere(spheres, {1.5, 0, 0}, 267, 0.125, 1);
        spheres.upload(stream);

        SpatialGridStorage sphereSpatialGrid;
        const Vec3 lower{-10, -2, -2}, upper{31, 17, 2};
        sphereSpatialGrid.build(spheres, lower, upper);
        sphereSpatialGrid.upload(stream);
        SphereRelatedInteractionStorage batch;
        batch.build(spheres);
        batch.upload(stream);
        std::map<Pair, Vec3> previousSprings;
        for (int step = 0; step < 2; ++step)
        {
            if (step == 1)
            {
                spheres.host(1).setPosition({-8, 0, 0});
                spheres.host(4).setPosition({0.125, 0, 0});
                spheres.upload<PointMass::PositionField>(stream);
            }
            launchUpdateParticleSpatialGridCellMapping(sphereSpatialGrid, spheres, stream);
            const int count = launchSearchSphereSphereContacts(batch, spheres, sphereSpatialGrid, stream);
            batch.contactRanges().download(stream);
            batch.contacts().download(stream);

            // Enumerate each pair once. Among mobile partners, the smaller radius owns the contact.
            std::set<Pair> expected;
            for (int first = 0; first < static_cast<int>(spheres.size()); ++first)
            {
                for (int second = first + 1; second < static_cast<int>(spheres.size()); ++second)
                {
                    const Sphere& a = spheres.host(first);
                    const Sphere& b = spheres.host(second);
                    const Real separation = distance(a.position(), b.position());
                    if ((a.inverseMass() == 0 && b.inverseMass() == 0) || separation == 0 ||
                        separation > a.radius() + b.radius())
                    {
                        continue;
                    }
                    if (a.inverseMass() == 0 || (b.inverseMass() != 0 && b.radius() < a.radius()))
                    {
                        expected.emplace(second, first);
                    }
                    else
                    {
                        expected.emplace(first, second);
                    }
                }
            }
            require(static_cast<int>(expected.size()) == count && batch.contactCount() == count, "sphere pair count");
            for (int row = 0; row < count; ++row)
            {
                SphereRelatedContact& contact = batch.contacts().host(row);
                const Pair pair{contact.masterParticleIndex(), contact.slaveParticleIndex()};
                require(expected.erase(pair) == 1, "duplicate, missing or reversed sphere pair");
                const auto& range = batch.contactRanges().host(pair.first);
                require(range.beginOffset() <= row && row < range.endOffset(), "sphere owner range");
                const auto& master = spheres.host(pair.first);
                const auto& slave = spheres.host(pair.second);
                const Real separation = distance(master.position(), slave.position());
                const Vec3 normal = (master.position() - slave.position()) / separation;
                const Real overlap = master.radius() + slave.radius() - separation;
                require(isNearlyEqual(contact.normal(), normal) && isNearlyEqual(contact.overlap(), overlap) &&
                        isNearlyEqual(contact.point(), slave.position() + (slave.radius() - 0.5 * overlap) * normal) &&
                        isNearlyEqual(contact.effectiveMass(), 1 / (master.inverseMass() + slave.inverseMass())) &&
                        isNearlyEqual(contact.effectiveRadius(), master.radius() * slave.radius() /
                                                               (master.radius() + slave.radius())), "sphere geometry");
                const auto history = previousSprings.find(pair);
                const Vec3 spring = history == previousSprings.end() ? Vec3{} : history->second;
                require(contact.slidingSpringDeformation() == spring && contact.rollingSpringDeformation() == 2 * spring &&
                        isNearlyEqual(contact.torsionalSpringDeformation(), 3 * spring.x * contact.normal()) &&
                        contact.force() == Vec3{} &&
                        contact.torque() == Vec3{} && contact.slidingElasticEnergy() == 0, "sphere row reuse");
                if (step == 0)
                {
                    const Vec3 tag{Real(pair.first + 1), Real(pair.second + 1), 1};
                    previousSprings.emplace(pair, tag);
                    contact.setSlidingSpringDeformation(tag);
                    contact.setRollingSpringDeformation(2 * tag);
                    contact.setTorsionalSpringDeformation(3 * tag.x * contact.normal());
                    contact.setForce(tag);
                    contact.setTorque(tag);
                    contact.setSlidingElasticEnergy(7);
                }
            }
            require(expected.empty(), "missing sphere pair");
            if (step == 0)
            {
                batch.contacts().upload(stream);
                batch.captureContactHistory(stream);
            }
        }
    }

    void checkSphereHistoryAfterSpatialGridReconfiguration(cudaStream_t stream)
    {
        SphereStorage spheres(2);
        setSphere(spheres, {}, 0, 1.5, 1);
        setSphere(spheres, {1.8, 0, 0}, 1, 0.5, 1);
        SphereRelatedInteractionStorage batch;
        const Vec3 sliding{0, 0.01, 0}, rolling{0, 0, 0.02}, torsional{0.03, 0, 0};
        for (int step = 0; step < 2; ++step)
        {
            if (step == 1)
            {
                batch.download(stream);
                // A distant sphere splits the original pair across two grid levels without changing its contact.
                spheres.resizeHost(3);
                setSphere(spheres, {10, 0, 0}, 2, 0.25, 1);
            }
            spheres.upload(stream);
            batch.build(spheres);
            batch.upload(stream);
            SpatialGridStorage sphereSpatialGrid;
            sphereSpatialGrid.build(spheres, {-4, -3, -3}, {12, 3, 3});
            require(sphereSpatialGrid.gridLevelCount() == step + 1, "expected a change from one grid level to two");
            sphereSpatialGrid.upload(stream);
            launchUpdateParticleSpatialGridCellMapping(sphereSpatialGrid, spheres, stream);
            require(launchSearchSphereSphereContacts(batch, spheres, sphereSpatialGrid, stream) == 1,
                    "persistent sphere contact");
            batch.contacts().download(stream);
            auto& contact = batch.contacts().host(0);
            if (step == 0)
            {
                contact.setSlidingSpringDeformation(sliding);
                contact.setRollingSpringDeformation(rolling);
                contact.setTorsionalSpringDeformation(torsional);
                batch.contacts().upload(stream);
                batch.captureContactHistory(stream);
            }
            else
            {
                require(contact.slidingSpringDeformation() == sliding && contact.rollingSpringDeformation() == rolling &&
                        contact.torsionalSpringDeformation() == torsional, "grid reconfiguration cleared sphere history");
            }
            require(contact.masterParticleIndex() == 1 && contact.slaveParticleIndex() == 0 &&
                    contact.normal() == Vec3::unitX() && isNearlyEqual(contact.overlap(), 0.2) &&
                    isNearlyEqual(contact.point(), Vec3{1.4, 0, 0}), "sphere contact geometry after grid configuration");
        }
    }

    SurfaceNode surfaceNode(const Vec3& position, Real area)
    {
        SurfaceNode node;
        node.setLocalPosition(position);
        node.setArea(area);
        return node;
    }

    void populateGeometries(GeometryStorage& geometries)
    {
        GeometryInput geometry;
        geometry.setGrid({-2, -2, -2}, {5, 5, 5}, 1);
        std::vector<Real> samples(125, 5);
        geometry.setSignedDistances(samples);
        geometry.setSurfaceNodes({surfaceNode({-0.5, -0.25, 0}, 1), surfaceNode({-0.25, 0.25, 0}, 3)});
        geometries.add(geometry);

        // The slave plane phi = x occupies a distinct interval in each packed geometry table.
        for (int index = 0; index < 125; ++index)
        {
            samples[index] = index % 5 - 2;
        }
        geometry.setSignedDistances(std::move(samples));
        geometry.setSurfaceNodes({surfaceNode({0, 2, 0}, 1)});
        geometries.add(geometry);
    }

    void setLevelSet(
        LevelSetParticleStorage& particles,
        const Vec3& position,
        int row,
        int geometry,
        Real inverseMass)
    {
        particles.host(row).setPosition(position);
        particles.host<LevelSetParticle::GeometryIndexField>(row) = geometry;
        particles.host<PointMass::InverseMassField>(row) = inverseMass;
    }

    /// Exercises standalone count-returning queries with matching sphere and plane contact surfaces.
    void checkStandaloneSphereVerletQueries(const GeometryStorage& geometries, cudaStream_t stream)
    {
        constexpr Real k_radius = 0.5;
        constexpr Real k_skin = 0.5;
        SphereStorage spheres(2);
        setSphere(spheres, {6, 0, 0}, 0, k_radius, 1);
        setSphere(spheres, {-k_radius, 0, 0}, 1, k_radius, 0);
        LevelSetParticleStorage planes(1);
        setLevelSet(planes, {}, 0, 1, 0);
        spheres.upload(stream);
        planes.upload(stream);

        SpatialGridStorage sphereSpatialGrid, levelSetParticleSpatialGrid;
        sphereSpatialGrid.build(spheres, {-4, -4, -4}, {8, 4, 4});
        levelSetParticleSpatialGrid.build(planes, geometries, {-4, -4, -4}, {8, 4, 4});
        sphereSpatialGrid.upload(stream);
        levelSetParticleSpatialGrid.upload(stream);
        SphereRelatedInteractionStorage sphereContacts, mixedContacts;
        for (auto* batch : {&sphereContacts, &mixedContacts})
        {
            batch->build(spheres);
            batch->upload(stream);
        }
        SphereRelatedVerletStorage sphereNeighbors, mixedNeighbors;
        sphereNeighbors.reset(spheres.size());
        mixedNeighbors.reset(spheres.size(), planes.size());
        sphereNeighbors.upload(stream);
        mixedNeighbors.upload(stream);
        // The first candidate and the first contact each force a fresh standalone graph and scan plan.
        require(sphereNeighbors.slaveParticleIndices().deviceRowCount() == 0 &&
                mixedNeighbors.slaveParticleIndices().deviceRowCount() == 0 &&
                sphereContacts.contacts().deviceRowCount() == 0 && mixedContacts.contacts().deviceRowCount() == 0,
                "standalone search must start with empty candidate and contact tables");

        // Empty -> buffered only -> contact without rebuild -> consume exactly the skin -> empty.
        constexpr Real k_masterX[] = {6, 0.625, 0.375, 0.375, 6};
        constexpr Real k_slaveSurfaceX[] = {0, 0, 0, 0.25, 0.25};
        for (int step = 0; step < 5; ++step)
        {
            spheres.host(0).setPosition({k_masterX[step], 0, 0});
            spheres.host(1).setPosition({k_slaveSurfaceX[step] - k_radius, 0, 0});
            planes.host(0).setPosition({k_slaveSurfaceX[step], 0, 0});
            spheres.upload<PointMass::PositionField>(stream);
            planes.upload<PointMass::PositionField>(stream);

            const int sphereCount = launchSearchSphereSphereContacts(
                sphereContacts, sphereNeighbors, sphereSpatialGrid, spheres, {}, {}, k_skin, stream);
            launchCheckSphereLevelSetVerletNeighbors(mixedNeighbors, spheres, planes, k_skin, stream);
            require(mixedNeighbors.hasValidNeighbors() == (step == 2), "mixed Verlet displacement decision");
            if (!mixedNeighbors.hasValidNeighbors())
            {
                launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, planes, stream);
            }
            const int mixedCount = launchSearchSphereLevelSetContacts(
                mixedContacts, mixedNeighbors, spheres, planes, geometries, levelSetParticleSpatialGrid,
                {}, {}, k_skin, stream);
            const Real overlap = k_slaveSurfaceX[step] + k_radius - k_masterX[step];
            const int expectedCount = overlap >= 0 ? 1 : 0;
            require(sphereCount == expectedCount && mixedCount == expectedCount, "standalone Verlet contact counts");

            for (auto* neighbors : {&sphereNeighbors, &mixedNeighbors})
            {
                if (step == 1)
                {
                    require(neighbors->slaveParticleIndices().deviceRowCount() >= 1,
                            "standalone candidate scan did not grow its table");
                }
                neighbors->neighborRanges().download(stream);
                neighbors->masterReferencePositions().download(stream);
                const int referenceStep = step == 2 ? 1 : step;
                require(neighbors->hasValidNeighbors() &&
                        neighbors->masterReferencePositions().host(0).x == k_masterX[referenceStep] &&
                        neighbors->neighborRanges().host(1).endOffset() == (step > 0 && step < 4 ? 1 : 0),
                        "standalone Verlet rebuild or reuse");
            }
            mixedNeighbors.slaveReferencePositions().download(stream);
            require(mixedNeighbors.slaveReferencePositions().host(0) == planes.host(0).position(),
                    "mixed Verlet slave reference");
            for (auto* batch : {&sphereContacts, &mixedContacts})
            {
                batch->download(stream);
                require(batch->contactCount() == expectedCount &&
                        batch->contactRanges().host(0).count() == expectedCount,
                        "standalone Verlet owner range");
                if (expectedCount != 0)
                {
                    const auto& contact = batch->contacts().host(0);
                    require(contact.masterParticleIndex() == 0 &&
                            contact.slaveParticleIndex() == (batch == &sphereContacts ? 1 : 0) &&
                            contact.overlap() == overlap && contact.normal() == Vec3::unitX() &&
                            contact.point().x == k_slaveSurfaceX[step] - 0.5 * overlap,
                            "standalone Verlet contact geometry");
                }
            }
        }
    }

    void checkMixed(const GeometryStorage& geometries, cudaStream_t stream)
    {
        LevelSetParticleStorage particles(2);
        setLevelSet(particles, {}, 0, 1, 0.5);
        setLevelSet(particles, {8, 0, 0}, 1, 1, 0);
        particles.host(0).setOrientation({0.5, 0.5, 0.5, 0.5}); // Local x points along world y.
        particles.upload(stream);
        SphereStorage spheres(3);
        setSphere(spheres, {0, 0.25, 0}, 0, 0.5, 0);
        setSphere(spheres, {8.25, 0, 0}, 1, 0.5, 0.25);
        setSphere(spheres, {8.25, 0, 0}, 2, 0.5, 0);
        spheres.upload(stream);
        SpatialGridStorage levelSetParticleSpatialGrid;
        levelSetParticleSpatialGrid.build(particles, geometries, {-3, -3, -3}, {12, 3, 3});
        levelSetParticleSpatialGrid.upload(stream);
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles, stream);
        SphereRelatedInteractionStorage batch;
        batch.build(spheres);
        batch.upload(stream);
        require(launchSearchSphereLevelSetContacts(
                    batch, spheres, particles, geometries, levelSetParticleSpatialGrid, stream) == 2,
                "mixed count");
        batch.contacts().download(stream);
        for (int row = 0; row < 2; ++row)
        {
            const auto& contact = batch.contacts().host(row);
            require(contact.masterParticleIndex() == row && contact.slaveParticleIndex() == row &&
                    contact.overlap() == 0.25 && contact.effectiveRadius() == 0.5 &&
                    contact.effectiveMass() == (row == 0 ? 2 : 4) &&
                    contact.normal() == (row == 0 ? Vec3::unitY() : Vec3::unitX()) &&
                    contact.point() == (row == 0 ? Vec3{0, -0.125, 0} : Vec3{7.875, 0, 0}),
                    "mixed world geometry or fixed-pair rule");
        }
    }

    void checkLevelSetDampingWithTouchingNode(const GeometryStorage& geometries, bool useDevice, cudaStream_t stream)
    {
        ParticleMaterialStorage particleMaterials(1);
        particleMaterials.host(0).setDensity(1);
        particleMaterials.host(0).setYoungModulus(1000);
        LevelSetContactMaterialStorage contactMaterials(1);
        auto& contactMaterial = contactMaterials.host(0);
        contactMaterial.setParticleMaterialIndices(particleMaterials, 0, 0);
        contactMaterial.setDashpotDampingEnabled(true);
        contactMaterial.setNormalDampingCoefficient(10);

        LevelSetParticleStorage particles(2);
        // The first master node penetrates this plane. The second lies exactly on it.
        setLevelSet(particles, {-0.25, 0, 0}, 0, 1, 0);
        setLevelSet(particles, {}, 1, 0, 1);
        particles.host(1).setVelocity(-Vec3::unitX());
        particles.host<LevelSetParticle::ParticleMaterialIndexField>(0) = 0;
        particles.host<LevelSetParticle::ParticleMaterialIndexField>(1) = 0;
        SpatialGridStorage levelSetParticleSpatialGrid;
        levelSetParticleSpatialGrid.build(particles, geometries, {-2, -2, -2}, {2, 2, 2});
        LevelSetInteractionStorage batch;
        batch.build(particles, geometries);
        BondMaterialStorage bondMaterials;

        if (useDevice)
        {
            particles.upload(stream);
            contactMaterials.upload(stream);
            batch.upload(stream);
            levelSetParticleSpatialGrid.upload(stream);
            launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles, stream);
            const int count =
                launchSearchLevelSetLevelSetContacts(batch, particles, geometries, levelSetParticleSpatialGrid, stream);
            require(count == 2, "GPU must keep both the penetrating and touching nodes");
            launchAssembleInteractionForces(particles, batch, contactMaterials, bondMaterials, 0.01, stream);
            particles.download<PointMass::ForceField>(stream);
            batch.download(stream);
        }
        else
        {
            launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles);
            const int count =
                launchSearchLevelSetLevelSetContacts(batch, particles, geometries, levelSetParticleSpatialGrid);
            require(count == 2, "CPU must keep both the penetrating and touching nodes");
            launchAssembleInteractionForces(particles, batch, contactMaterials, bondMaterials, 0.01);
        }

        const auto& neighbor = batch.particleNeighbors().host(0);
        require(neighbor.totalContactArea() == 4 && neighbor.totalPenetratingNodeArea() == 1,
                "Only penetrating area contributes to nodal effective mass");
        const auto& penetratingContact = batch.contacts().host(0);
        const auto& touchingContact = batch.contacts().host(1);
        require(penetratingContact.overlap() == 0.25 && penetratingContact.effectiveMass() == 1 &&
                penetratingContact.force() == 10 * Vec3::unitX(), "Penetrating node must retain the full pair dashpot");
        require(touchingContact.overlap() == 0 && touchingContact.area() == 3 &&
                touchingContact.effectiveMass() == 0 && touchingContact.force() == Vec3::zero(),
                "Touching node must keep its area without carrying force or effective mass");
        require(particles.host(1).force() == 10 * Vec3::unitX() &&
                particles.host(0).force() == -10 * Vec3::unitX(), "Dashpot reactions must be equal and opposite");
    }

    void checkNodes(const GeometryStorage& geometries, cudaStream_t stream)
    {
        LevelSetParticleStorage particles(3);
        setLevelSet(particles, {}, 0, 1, 0.25);
        setLevelSet(particles, {}, 1, 0, 0.25); // Smaller dynamic body owns the nodes despite the larger row index.
        setLevelSet(particles, {8, 0, 0}, 2, 1, 0);
        particles.upload(stream);
        SpatialGridStorage levelSetParticleSpatialGrid;
        levelSetParticleSpatialGrid.build(particles, geometries, {-2, -2, -2}, {10, 2, 2});
        levelSetParticleSpatialGrid.upload(stream);
        LevelSetInteractionStorage batch;
        batch.build(particles, geometries);
        batch.upload(stream);
        for (int step = 0; step < 3; ++step)
        {
            if (step == 1)
            {
                particles.host(0).setPosition({-0.375, 0, 0});
                particles.host(2).setPosition({});
            }
            else if (step == 2)
            {
                particles.host(1).setPosition({6, 0, 0});
            }
            particles.upload<PointMass::PositionField>(stream);
            launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles, stream);
            const int count =
                launchSearchLevelSetLevelSetContacts(batch, particles, geometries, levelSetParticleSpatialGrid, stream);
            require(count == (step == 0 ? 2 : (step == 1 ? 3 : 0)), "LS node contact count");
            batch.particleNeighborRanges().download(stream);
            batch.particleNeighbors().download(stream);
            batch.nodeContactRanges().download(stream);
            require(batch.contactCount() == count, "LS final node end offset");
            const auto& candidates = batch.particleNeighborRanges().host(1);
            require(candidates.count() == (step < 2 ? step + 1 : 0), "LS candidate count and device growth");
            std::set<int> uniqueSlaves;
            for (int candidateIndex = candidates.beginOffset(); candidateIndex < candidates.endOffset(); ++candidateIndex)
            {
                const auto& candidate = batch.particleNeighbors().host(candidateIndex);
                const int slave = candidate.neighborParticleIndex();
                require((slave == 0 || (step == 1 && slave == 2)) && uniqueSlaves.insert(slave).second,
                        "unexpected or duplicate LS candidate");
                require(candidate.totalContactArea() == (step == 1 && slave == 0 ? 1 : 4), "LS active pair area");
            }
            batch.contacts().download(stream);
            std::set<Pair> actual;
            for (int contactIndex = 0; contactIndex < count; ++contactIndex)
            {
                auto& contact = batch.contacts().host(contactIndex);
                const int node = contact.globalSurfaceNodeIndex();
                const int slave = contact.slaveParticleIndex();
                require(contact.masterParticleIndex() == 1 && (node == 1 || node == 2) &&
                        uniqueSlaves.count(slave) && actual.emplace(node, slave).second, "LS contact identity");
                const auto& range = batch.nodeContactRanges().host(node);
                require(contactIndex >= range.beginOffset() && contactIndex < range.endOffset(), "LS node owner range");
                const Vec3 position = node == 1 ? Vec3{-0.5, -0.25, 0} : Vec3{-0.25, 0.25, 0};
                const Real overlap = particles.host(slave).position().x - position.x;
                const Real area = node == 1 ? 1 : 3;
                const Real mass = slave == 2 ? area : (step == 1 ? 2 : 0.5 * area);
                require(overlap > 0 && contact.overlap() == overlap && contact.area() == area &&
                        contact.effectiveMass() == mass && contact.normal() == Vec3::unitX() &&
                        contact.point() == position + (0.5 * overlap) * Vec3::unitX(), "nodal geometry or mass");
                const Vec3 spring = step == 1 && slave == 0 ? Vec3{Real(node), 5, 7} : Vec3{};
                require(contact.tangentialSpringDeformation() == spring && contact.force() == Vec3{} &&
                        contact.tangentialElasticEnergy() == 0, "LS history keyed by node and slave");
                if (step == 0)
                {
                    contact.setTangentialSpringDeformation({Real(node), 5, 7});
                    contact.setForce(Vec3::one());
                    contact.setTangentialElasticEnergy(9);
                }
            }
            if (step == 0)
            {
                batch.contacts().upload(stream);
                batch.captureContactHistory(stream);
            }
        }
    }

    void checkEqualLevelSetRadii(const GeometryStorage& geometries, cudaStream_t stream)
    {
        LevelSetParticleStorage particles(2);
        setLevelSet(particles, {-0.25, -0.5, 0}, 0, 1, 1);
        setLevelSet(particles, {}, 1, 1, 1);
        particles.upload(stream);
        SpatialGridStorage levelSetParticleSpatialGrid;
        levelSetParticleSpatialGrid.build(particles, geometries, {-3, -3, -3}, {3, 3, 3});
        levelSetParticleSpatialGrid.upload(stream);
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles, stream);
        LevelSetInteractionStorage batch;
        batch.build(particles, geometries);
        batch.upload(stream);
        require(launchSearchLevelSetLevelSetContacts(
                    batch, particles, geometries, levelSetParticleSpatialGrid, stream) == 1,
                "equal-radius LS count");
        batch.contacts().download(stream);
        const auto& contact = batch.contacts().host(0);
        require(contact.masterParticleIndex() == 0 && contact.slaveParticleIndex() == 1 &&
                contact.globalSurfaceNodeIndex() == 0 && contact.overlap() == 0.25, "equal-radius LS owner");
    }

    void checkEmpty(cudaStream_t stream)
    {
        GeometryStorage geometries;
        SphereStorage spheres;
        LevelSetParticleStorage particles;
        spheres.upload(stream);
        particles.upload(stream);
        geometries.upload(stream);
        SpatialGridStorage sphereSpatialGrid, levelSetParticleSpatialGrid;
        sphereSpatialGrid.build(spheres, {}, {1, 1, 1});
        levelSetParticleSpatialGrid.build(particles, geometries, {}, {1, 1, 1});
        sphereSpatialGrid.upload(stream);
        levelSetParticleSpatialGrid.upload(stream);
        launchUpdateParticleSpatialGridCellMapping(sphereSpatialGrid, spheres, stream);
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles, stream);
        SphereRelatedInteractionStorage sphereBatch;
        sphereBatch.build(spheres);
        sphereBatch.upload(stream);
        LevelSetInteractionStorage nodeBatch;
        nodeBatch.build(particles, geometries);
        nodeBatch.upload(stream);
        require(launchSearchSphereSphereContacts(sphereBatch, spheres, sphereSpatialGrid, stream) == 0 &&
                    launchSearchSphereLevelSetContacts(
                        sphereBatch, spheres, particles, geometries, levelSetParticleSpatialGrid, stream) == 0 &&
                    launchSearchLevelSetLevelSetContacts(
                        nodeBatch, particles, geometries, levelSetParticleSpatialGrid, stream) == 0,
                "empty batches");

        spheres.resizeHost(1);
        setSphere(spheres, {}, 0, 0.5, 1);
        spheres.upload(stream);
        sphereBatch.build(spheres);
        sphereBatch.upload(stream);
        require(launchSearchSphereLevelSetContacts(
                    sphereBatch, spheres, particles, geometries, levelSetParticleSpatialGrid, stream) == 0,
                "nonempty sphere batch against empty grid");
        sphereBatch.contactRanges().download(stream);
        require(sphereBatch.contactRanges().host(0).count() == 0 && sphereBatch.contactCount() == 0,
                "empty target leaves a zero owner range");
    }
}

int main()
{
    fundem::test::CudaTestStream testStream;
    const auto stream = testStream.get();
    checkNeighborCacheDefaults(stream);
    checkEmpty(stream);
    for (bool useDevice : {false, true})
    {
        // Both signed offsets are smaller than the padding used to select candidates.
        checkObliqueTangencyForces(useDevice, -0x1p-53, stream);
        checkObliqueTangencyForces(useDevice, 0, stream);
        checkObliqueTangencyForces(useDevice, 0x1p-53, stream);
        checkObliqueTangencyForces(useDevice, 0.0001, stream);
    }
    checkWideSpatialGridContacts({2, 2, 2}, 2000, 0, stream);
    checkWideSpatialGridContacts({0.001, 128, 128}, 65536, 0, stream);
    checkWideSpatialGridContacts({128, 128, 128}, 65536, 25, stream);
    // A touching slave is in the upper and lower neighboring cell respectively.
    checkSpatialCellBoundary(-0.10000000000000007, 0.09999999999999994, stream);
    checkSpatialCellBoundary(0.49999999999999994, 0.29999999999999993, stream);
    checkSpheres(stream);
    checkSphereHistoryAfterSpatialGridReconfiguration(stream);
    fundem::GeometryStorage geometries;
    populateGeometries(geometries);
    geometries.upload(stream);
    checkStandaloneSphereVerletQueries(geometries, stream);
    // The legacy stream orders replay even though CUDA requires capture on a different stream.
    checkStandaloneSphereVerletQueries(geometries, nullptr);
    checkNodes(geometries, cudaStreamLegacy);
    checkMixed(geometries, stream);
    checkNodes(geometries, stream);
    for (bool useDevice : {false, true})
    {
        checkLevelSetDampingWithTouchingNode(geometries, useDevice, stream);
    }
    checkEqualLevelSetRadii(geometries, stream);
}
