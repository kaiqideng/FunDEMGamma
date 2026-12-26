/// @file levelSetSearchBoundsGpu.cu
#include "../CudaTestStream.h"
#include "execution/cpu/contactSearch.h"
#include "execution/cpu/updateParticleSpatialGridCellMapping.h"
#include "execution/gpu/contactSearchKernel.h"
#include "execution/gpu/updateParticleSpatialGridCellMappingKernel.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "spatialGrid/storage/SpatialGridStorage.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
    using namespace fundem;

    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    template <class t_distance>
    void sampleSdfGrid(GeometryInput& input, const t_distance& distance, int sdfCellsFromOrigin, Real sdfGridSpacing)
    {
        const Real lower = -sdfCellsFromOrigin * sdfGridSpacing;
        const int count = 2 * sdfCellsFromOrigin + 1;
        input.setGrid({lower, lower, lower}, {count, count, count}, sdfGridSpacing);
        std::vector<Real> samples;
        for (int z = 0; z < count; ++z)
        {
            for (int y = 0; y < count; ++y)
            {
                for (int x = 0; x < count; ++x)
                {
                    samples.push_back(distance(
                        Vec3{lower + x * sdfGridSpacing, lower + y * sdfGridSpacing, lower + z * sdfGridSpacing}));
                }
            }
        }
        input.setSignedDistances(std::move(samples));
    }

    SurfaceNode node(const Vec3& position)
    {
        SurfaceNode result;
        result.setLocalPosition(position);
        result.setArea(1);
        return result;
    }

    int addCube(GeometryStorage& shapes, Real halfWidth, Real sdfGridSpacing)
    {
        GeometryInput input;
        sampleSdfGrid(input, [halfWidth](const Vec3& localPosition)
        {
            const Vec3 faceOffset{std::abs(localPosition.x) - halfWidth, std::abs(localPosition.y) - halfWidth, std::abs(localPosition.z) - halfWidth};
            return norm(Vec3{std::max(0., faceOffset.x), std::max(0., faceOffset.y), std::max(0., faceOffset.z)}) +
                   std::min(0., std::max({faceOffset.x, faceOffset.y, faceOffset.z}));
        }, static_cast<int>(halfWidth / sdfGridSpacing) + 1, sdfGridSpacing);
        std::vector<SurfaceNode> nodes;
        for (int z : {-1, 1})
        {
            for (int y : {-1, 1})
            {
                for (int x : {-1, 1})
                {
                    nodes.push_back(node({x * halfWidth, y * halfWidth, z * halfWidth}));
                }
            }
        }
        input.setSurfaceNodes(std::move(nodes));
        const Real volume = 8 * halfWidth * halfWidth * halfWidth;
        input.setVolume(volume);
        input.setUnitDensityInertiaTensor((volume * 2 * halfWidth * halfWidth / 3) * Mat3::identity());
        return shapes.add(input);
    }

    int addCapsule(GeometryStorage& shapes)
    {
        GeometryInput input;
        sampleSdfGrid(input, [](const Vec3& p)
        {
            return norm(Vec3{std::max(0., std::abs(p.x) - 1), p.y, p.z}) - 0.625;
        }, 16, 0.125);
        // These rings lie on the surface. The distance field also represents the unsampled tips at x = ±1.625.
        std::vector<SurfaceNode> nodes;
        for (Real x : {-1.375, 1.375})
        {
            nodes.push_back(node({x, 0.5, 0}));
            nodes.push_back(node({x, -0.5, 0}));
            nodes.push_back(node({x, 0, 0.5}));
            nodes.push_back(node({x, 0, -0.5}));
        }
        input.setSurfaceNodes(std::move(nodes));
        return shapes.add(input);
    }

    void checkPlaneTangency(const ParticleMaterialStorage& particleMaterials, cudaStream_t stream)
    {
        GeometryInput plane;
        // The surface x = 0 lies 256 cells from the grid origin.
        plane.setGrid({-256, -1, -1}, {259, 3, 3}, 1);
        std::vector<Real> samples;
        for (int row = 0; row < 9; ++row)
        {
            for (int x = -256; x <= 2; ++x)
            {
                samples.push_back(x);
            }
        }
        plane.setSignedDistances(std::move(samples));
        plane.setSurfaceNodes({node({})});
        GeometryStorage shapes;
        const int geometryIndex = shapes.add(plane);
        LevelSetParticleStorage walls(1);
        walls.host(0).setGeometryAndParticleMaterialIndices(shapes, particleMaterials, geometryIndex, 0);
        SphereStorage spheres(3);
        constexpr Real k_radius = 0.1;
        constexpr Real k_gap = 1e-12;
        for (int index = 0; index < 3; ++index)
        {
            spheres.host(index).setRadiusAndParticleMaterialIndex(particleMaterials, k_radius, 0);
        }
        spheres.host(0).setPosition({k_radius, 0, 0});
        spheres.host(1).setPosition({k_radius + k_gap, 0, 0});
        spheres.host(2).setPosition({k_radius - k_gap, 0, 0});

        const auto checkContacts = [](const SphereRelatedInteractionStorage& batch, int count)
        {
            require(count == 2, "tangent sphere and shallow penetration must contact the plane");
            const auto& touching = batch.contacts().host(0);
            const auto& penetrating = batch.contacts().host(1);
            require(touching.masterParticleIndex() == 0 && touching.overlap() == 0,
                    "sphere tangent to the plane must have zero overlap");
            require(penetrating.masterParticleIndex() == 2 && std::abs(penetrating.overlap() - k_gap) < 1e-14,
                    "resolve the shallow penetration and exclude the separated sphere");
        };
        SpatialGridStorage levelSetParticleSpatialGrid;
        levelSetParticleSpatialGrid.build(walls, shapes, {-2, -2, -2}, {2, 2, 2});
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, walls);
        SphereRelatedInteractionStorage hostBatch;
        hostBatch.build(spheres);
        checkContacts(
            hostBatch,
            launchSearchSphereLevelSetContacts(hostBatch, spheres, walls, shapes, levelSetParticleSpatialGrid));

        walls.upload(stream);
        spheres.upload(stream);
        shapes.upload(stream);
        levelSetParticleSpatialGrid.upload(stream);
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, walls, stream);
        SphereRelatedInteractionStorage deviceBatch;
        deviceBatch.build(spheres);
        deviceBatch.upload(stream);
        const int count = launchSearchSphereLevelSetContacts(
            deviceBatch, spheres, walls, shapes, levelSetParticleSpatialGrid, stream);
        deviceBatch.contacts().download(stream);
        checkContacts(deviceBatch, count);
    }

    void checkSphereAtTip(
        const GeometryStorage& shapes,
        const ParticleMaterialStorage& particleMaterials,
        int capsule,
        cudaStream_t stream)
    {
        LevelSetParticleStorage particles(1);
        particles.host(0).setGeometryAndParticleMaterialIndices(shapes, particleMaterials, capsule, 0);
        particles.upload(stream);
        SpatialGridStorage levelSetParticleSpatialGrid;
        levelSetParticleSpatialGrid.build(particles, shapes, {-2, -0.25, -0.25}, {3, 1, 1});
        levelSetParticleSpatialGrid.upload(stream);
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles, stream);

        SphereStorage spheres(1);
        spheres.host(0).setRadiusAndParticleMaterialIndex(particleMaterials, 0.3125, 0);
        spheres.host(0).setPosition({1.875, 0, 0});
        spheres.upload(stream);
        SphereRelatedInteractionStorage batch;
        batch.build(spheres);
        batch.upload(stream);
        require(launchSearchSphereLevelSetContacts(
                    batch, spheres, particles, shapes, levelSetParticleSpatialGrid, stream) == 1,
                "sphere reaches the capsule beyond every surface node");
        batch.contacts().download(stream);
        require(batch.contacts().host(0).overlap() == 0.0625, "sphere overlap at unsampled tip");
    }

    void checkLevelSetSearchStart(
        const GeometryStorage& shapes,
        const ParticleMaterialStorage& particleMaterials,
        int cube,
        int tinyCube,
        cudaStream_t stream)
    {
        LevelSetParticleStorage particles(4);
        for (int row = 0; row < 4; ++row)
        {
            particles.host(row).setGeometryAndParticleMaterialIndices(shapes, particleMaterials, row % 2 ? tinyCube : cube, 0);
        }
        particles.host(1).setPosition({-1, 0, 0});
        particles.host(2).setPosition({2, 0.25, 0.25});
        particles.host(3).setPosition({1 + 1.0 / 32, 1, 1});
        particles.host(3).setInfiniteMass();

        SpatialGridStorage levelSetParticleSpatialGrid;
        const Vec3 lower{-3, -2, -2}, upper{4, 2, 2};
        levelSetParticleSpatialGrid.build(particles, shapes, lower, upper);
        require(levelSetParticleSpatialGrid.gridLevelCount() == 4 && levelSetParticleSpatialGrid.particleCount(1) == 0,
                "empty band between mobile LS sizes");
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles);
        const Real coarseRadius = shapes.geometry(cube).boundingRadius();
        const int coarseLevel = findFirstSpatialGridLevelIndex(levelSetParticleSpatialGrid, coarseRadius);
        require(coarseLevel == 2 && findFirstSpatialGridLevelIndex(levelSetParticleSpatialGrid,
                                                                   shapes.geometry(tinyCube).boundingRadius()) == 0,
                "LS search starts at the owner's populated grid level");
        std::set<int> visited;
        visitGridCandidates(levelSetParticleSpatialGrid, particles.host(0).position(), [&](int row)
            {
                visited.insert(row);
            }, coarseRadius,
                            coarseLevel);
        require(visited == std::set<int>{0, 2, 3},
                "coarse LS search skips finer mobile rows and visits the smaller fixed row");

        const auto checkResults = [](const LevelSetInteractionStorage& batch, int count)
        {
            std::set<std::pair<int, int>> pairs{{0, 2}, {0, 3}, {1, 0}, {2, 3}};
            for (int owner = 0; owner < 4; ++owner)
            {
                const auto& range = batch.particleNeighborRanges().host(owner);
                for (int row = range.beginOffset(); row < range.endOffset(); ++row)
                {
                    require(pairs.erase({owner, batch.particleNeighbors().host(row).neighborParticleIndex()}) == 1,
                            "unexpected or repeated LS candidate");
                }
            }
            require(pairs.empty(), "missing LS candidate across grid levels");
            // One large corner touches both slaves. Four corners of the mobile tiny cube penetrate the first cube.
            std::set<std::pair<int, int>> nodes{{7, 2}, {7, 3}, {9, 0}, {11, 0}, {13, 0}, {15, 0}};
            require(count == static_cast<int>(nodes.size()), "layered LS contact count");
            for (int row = 0; row < count; ++row)
            {
                const auto& contact = batch.contacts().host(row);
                require(nodes.erase({contact.globalSurfaceNodeIndex(), contact.slaveParticleIndex()}) == 1,
                        "unexpected or repeated LS node contact");
            }
        };
        LevelSetInteractionStorage hostBatch;
        hostBatch.build(particles, shapes);
        checkResults(hostBatch,
                     launchSearchLevelSetLevelSetContacts(hostBatch, particles, shapes, levelSetParticleSpatialGrid));

        particles.upload(stream);
        levelSetParticleSpatialGrid.upload(stream);
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles, stream);
        LevelSetInteractionStorage deviceBatch;
        deviceBatch.build(particles, shapes);
        deviceBatch.upload(stream);
        const int count =
            launchSearchLevelSetLevelSetContacts(deviceBatch, particles, shapes, levelSetParticleSpatialGrid, stream);
        deviceBatch.particleNeighborRanges().download(stream);
        deviceBatch.particleNeighbors().download(stream);
        deviceBatch.contacts().download(stream);
        checkResults(deviceBatch, count);
    }

    void checkFaceNodes(
        const GeometryStorage& shapes,
        const ParticleMaterialStorage& particleMaterials,
        const Vec3& masterPosition,
        int masterShape,
        int slaveShape,
        bool touching,
        cudaStream_t stream)
    {
        LevelSetParticleStorage particles(2);
        particles.host(0).setGeometryAndParticleMaterialIndices(shapes, particleMaterials, masterShape, 0);
        particles.host(1).setGeometryAndParticleMaterialIndices(shapes, particleMaterials, slaveShape, 0);
        particles.host(0).setPosition(masterPosition);
        particles.upload(stream);
        SpatialGridStorage levelSetParticleSpatialGrid;
        levelSetParticleSpatialGrid.build(particles, shapes, {-2, -0.25, -0.25}, {3, 1, 1});
        levelSetParticleSpatialGrid.upload(stream);
        launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles, stream);
        LevelSetInteractionStorage batch;
        batch.build(particles, shapes);
        batch.upload(stream);
        require(launchSearchLevelSetLevelSetContacts(batch, particles, shapes, levelSetParticleSpatialGrid, stream) ==
                    4,
                "all four master face nodes reach the slave");
        batch.contacts().download(stream);
        for (int contactIndex = 0; contactIndex < 4; ++contactIndex)
        {
            const auto& contact = batch.contacts().host(contactIndex);
            require(contact.masterParticleIndex() == 0 && contact.slaveParticleIndex() == 1 &&
                    contact.globalSurfaceNodeIndex() == 2 * contactIndex, "owner or contacting face changed");
            require(touching ? contact.overlap() == 0 : contact.overlap() > 0, "nodal overlap");
        }
    }
}

int main()
{
    using namespace fundem;
    test::CudaTestStream testStream;
    const auto stream = testStream.get();
    ParticleMaterialStorage particleMaterials(1);
    particleMaterials.host(0).setDensity(1);
    particleMaterials.host(0).setYoungModulus(100);
    particleMaterials.host(0).setPoissonRatio(0.25);
    checkPlaneTangency(particleMaterials, stream);
    GeometryStorage shapes;
    const int capsule = addCapsule(shapes);
    const int smallCube = addCube(shapes, 0.125, 0.125);
    const int cube = addCube(shapes, 1, 0.125);
    const int coarseCube = addCube(shapes, 1, 0.5);
    const int tinyCube = addCube(shapes, 1.0 / 32, 1.0 / 32);
    shapes.upload(stream);

    checkLevelSetSearchStart(shapes, particleMaterials, cube, tinyCube, stream);
    checkSphereAtTip(shapes, particleMaterials, capsule, stream);
    checkFaceNodes(shapes, particleMaterials, {1.71875, 0, 0}, smallCube, capsule, false, stream);
    // The upper corner is (1,1,1), whose squared norm exceeds the rounded square of sqrt(3).
    checkFaceNodes(shapes, particleMaterials, {1.125, 0.875, 0.875}, smallCube, cube, true, stream);
    // Equal surface-node radii use original row order even with different SDF resolutions.
    checkFaceNodes(shapes, particleMaterials, {2, 0, 0}, coarseCube, cube, true, stream);
}
