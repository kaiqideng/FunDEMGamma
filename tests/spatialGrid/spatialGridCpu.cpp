/// @file spatialGridCpu.cpp
#include "execution/cpu/contactSearch.h"
#include "execution/cpu/updateParticleGridCellMapping.h"
#include "geometry/storage/GeometryStorage.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"
#include "spatialGrid/storage/GridCellStorage.h"
#include "spatialGrid/storage/SortedGridParticleStorage.h"
#include "spatialGrid/storage/SpatialGridStorage.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{
    using namespace fundem;

    static_assert(std::is_same_v<decltype(std::declval<SpatialGridStorage&>().cells()), const GridCellStorage&>);
    static_assert(std::is_same_v<decltype(std::declval<SpatialGridStorage&>().sortedParticles()),
                                 const SortedGridParticleStorage&>);

    void require(bool passed, const char* description)
    {
        if (!passed)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }

    template <class t_exception, class t_operation>
    void requireException(const t_operation& operation, const char* description)
    {
        try
        {
            operation();
        }
        catch (const t_exception&)
        {
            return;
        }
        require(false, description);
    }

    void addSphere(SphereStorage& spheres, Real diameter, bool fixed = false)
    {
        const std::size_t row = spheres.size();
        spheres.resizeHost(row + 1);
        spheres.host<Sphere::RadiusField>(row) = diameter / 2;
        spheres.host<PointMass::InverseMassField>(row) = fixed ? 0 : 1;
    }

    void checkAdaptive()
    {
        const Vec3 upper{64, 64, 64};
        SpatialGridStorage grid;
        SphereStorage spheres;
        addSphere(spheres, 8, true);
        addSphere(spheres, 64);
        addSphere(spheres, 1);
        addSphere(spheres, 6);
        addSphere(spheres, 2);
        grid.build(spheres, {}, upper);
        require(grid.gridLevelCount() == 4, "three size bands followed by a fixed level");
        require(grid.gridLevel(0).sortedParticleRowBegin == 0 && grid.gridLevel(0).sortedParticleRowEnd == 2 &&
                grid.gridLevel(1).sortedParticleRowBegin == 2 && grid.gridLevel(1).sortedParticleRowEnd == 3 &&
                grid.gridLevel(2).sortedParticleRowBegin == 3 && grid.gridLevel(2).sortedParticleRowEnd == 4 &&
                grid.gridLevel(3).sortedParticleRowBegin == 4 && grid.gridLevel(3).sortedParticleRowEnd == 5 && grid.gridLevel(3).isFixedParticleGridLevel,
                "diameter and mass assignment");
        const int largestDiameters[]{2, 6, 64, 8};
        const int expectedAxisCounts[]{32, 10, 1, 8};
        for (int gridLevelIndex = 0; gridLevelIndex < grid.gridLevelCount(); ++gridLevelIndex)
        {
            const auto& gridLevel = grid.gridLevel(gridLevelIndex);
            require(gridLevel.maximumParticleDiameter == largestDiameters[gridLevelIndex],
                    "each level records its largest particle diameter");
            for (int axis = 0; axis < 3; ++axis)
            {
                require(gridLevel.cellCountsPerAxis[axis] == expectedAxisCounts[gridLevelIndex] &&
                        gridLevel.inverseCellSize[axis] == expectedAxisCounts[gridLevelIndex] / 64.0,
                        "each level sizes its cells from its actual largest diameter");
            }
        }
        const SortedGridParticleStorage& entries = grid.sortedParticles();
        const GridCellStorage& cells = grid.cells();
        const int originalIndices[]{2, 4, 3, 1, 0};
        for (int row = 0; row < 5; ++row)
        {
            require(entries.host(row).particleIndex() == originalIndices[row] &&
                    entries.host(row).cellHash() == -1, "initialization groups original particle indices by level and leaves cell hashes unassigned");
        }
        require(grid.cellCount() == 0 && cells.size() == 5 && cells.host(0).cellHash() == -1,
                "sparse cells reserve one row per particle");
        launchUpdateParticleGridCellMapping(grid, spheres);
        require(grid.cellCount() == 4 && grid.cellCount(0) == 1 && grid.cells().host(0).cellHash() == 0 &&
                grid.cells().host(0).sortedParticleRowBegin() == 0 && grid.cells().host(0).sortedParticleRowEnd() == 2 &&
                grid.cells().host(1).cellHash() == -1, "the CPU mapping update publishes occupied cells within their reserved levels");
        requireException<std::out_of_range>([&]
            {
                grid.gridLevel(grid.gridLevelCount());
            }, "reject inactive level");

        SphereStorage thresholdSpheres;
        addSphere(thresholdSpheres, 1);
        addSphere(thresholdSpheres, 4);
        grid.build(thresholdSpheres, {}, upper);
        require(grid.gridLevelCount() == 1, "diameter ratio four uses one band");
        thresholdSpheres.host<Sphere::RadiusField>(1) = 8;
        grid.build(thresholdSpheres, {}, upper);
        require(grid.gridLevelCount() == 2, "diameter ratio sixteen uses two bands");

        addSphere(thresholdSpheres, 4);
        addSphere(thresholdSpheres, 64);
        grid.build(thresholdSpheres, {}, upper);
        require(grid.particleCount(0) == 2 && grid.particleCount(1) == 1 && grid.particleCount(2) == 1 &&
                grid.sortedParticles().host(1).particleIndex() == 2 && grid.sortedParticles().host(2).particleIndex() == 1,
                "diameters equal to internal band limits remain in the lower band");

        SphereStorage separatedSizes;
        addSphere(separatedSizes, 1);
        addSphere(separatedSizes, 64);
        grid.build(separatedSizes, {}, upper);
        const auto& emptyLevel = grid.gridLevel(1);
        require(grid.particleCount(1) == 0 && emptyLevel.maximumParticleDiameter == 0 &&
                emptyLevel.cellCountsPerAxis[0] == 1 && emptyLevel.cellCountsPerAxis[1] == 1 &&
                emptyLevel.cellCountsPerAxis[2] == 1, "empty size band has a single cell");
        require(findParticleSearchGridLevel(grid, 0.5) == 0 && findParticleSearchGridLevel(grid, 32) == 2,
                "mobile sphere search starts in its assigned band across an empty level");

        SphereStorage fixedSpheres;
        addSphere(fixedSpheres, 6, true);
        grid.build(fixedSpheres, {}, {});
        require(grid.gridLevelCount() == 1 && grid.gridLevel(0).isFixedParticleGridLevel &&
                grid.maximumBoundary() == Vec3{6, 6, 6}, "fixed-only grid expands collapsed axes");
        SphereStorage empty;
        grid.build(empty, {}, {});
        require(grid.gridLevelCount() == 1 && grid.particleCount() == 0 && grid.cellCount() == 0 &&
                grid.gridLevel(0).maximumParticleDiameter == 0, "empty adaptive grid");
    }

    void checkReconfiguration()
    {
        SpatialGridStorage grid;
        SphereStorage spheres;
        addSphere(spheres, 2);
        addSphere(spheres, 5);
        spheres.host(0).setPosition({12, 8, 0});
        grid.build(spheres, {}, {16, 10, 0});
        const auto& gridLevel = grid.gridLevel(0);
        require(grid.gridLevelCount() == 1 && grid.maximumBoundary() == Vec3{16, 10, 5} &&
                gridLevel.cellCountsPerAxis[0] == 3 && gridLevel.cellCountsPerAxis[1] == 2 &&
                gridLevel.cellCountsPerAxis[2] == 1 && gridLevel.inverseCellSize == Vec3{3.0 / 16, 0.2, 0.2} &&
                gridLevel.maximumParticleDiameter == 5, "the largest diameter sets cell widths and expands collapsed axes");
        launchUpdateParticleGridCellMapping(grid, spheres);
        require(grid.cellCount() == 2 && grid.cells().host(1).cellHash() == 5 && grid.sortedParticles().host(0).particleIndex() == 1,
                "the CPU mapping update sorts particles into occupied cells");

        const Real infinity = std::numeric_limits<Real>::infinity();
        requireException<std::invalid_argument>([&]
            {
                grid.build(spheres, {}, {1, infinity, 1});
            },
                                                "reject nonfinite boundary");
        requireException<std::invalid_argument>([&]
            {
                grid.build(spheres, {}, {3, 4, -1});
            },
                                                "reject reversed bounds");
        require(grid.cellCount() == 2 && grid.minimumBoundary() == Vec3::zero() &&
                grid.maximumBoundary() == Vec3{16, 10, 5} && grid.cells().host(1).cellHash() == 5 &&
                grid.sortedParticles().host(0).particleIndex() == 1, "invalid grid initialization preserves the previous particle mapping");

        spheres.host<Sphere::RadiusField>(1) = 1;
        grid.build(spheres, {}, {16, 10, 0});
        require(grid.gridLevel(0).maximumParticleDiameter == 2 && grid.maximumBoundary().z == 2 &&
                grid.gridLevel(0).cellCountsPerAxis[0] == 8 && grid.gridLevel(0).cellCountsPerAxis[1] == 5 &&
                grid.cellCount() == 0, "reconfiguration updates dimensions and clears previous occupied ranges");
        launchUpdateParticleGridCellMapping(grid, spheres);
        require(grid.cells().host(1).cellHash() == 38, "the next mapping update hashes positions using the new cell widths");

        spheres.host(0).setPosition({});
        launchUpdateParticleGridCellMapping(grid, spheres);
        require(grid.gridLevelCount() == 1 && grid.gridLevel(0).inverseCellSize == Vec3{0.5, 0.5, 0.5} &&
                grid.cellCount() == 1 && grid.cells().host(0).cellHash() == 0 &&
                grid.cells().host(0).sortedParticleRowEnd() == 2,
                "moving a sphere changes its cell mapping within the initialized grid dimensions");

        SphereStorage oneSphere;
        constexpr Real k_smallDiameter = 0x1p-41;
        addSphere(oneSphere, k_smallDiameter);
        const Vec3 smallDomain = 4 * k_smallDiameter * Vec3::one();
        grid.build(oneSphere, {}, smallDomain);
        require(grid.gridLevel(0).cellCountsPerAxis[0] == 4 &&
                grid.gridLevel(0).maximumParticleDiameter == k_smallDiameter,
                "small positive diameter sizes the grid");
    }

    void checkWideSparseGrid()
    {
        SphereStorage spheres;
        addSphere(spheres, 0.001);
        addSphere(spheres, 0.064);
        spheres.host(0).setPosition({1.9995, 1.9995, 1.9995});
        SpatialGridStorage grid;
        grid.build(spheres, {}, {2, 2, 2});
        launchUpdateParticleGridCellMapping(grid, spheres);
        const auto& fineCounts = grid.gridLevel(0).cellCountsPerAxis;
        require(fineCounts[0] == 2000 && fineCounts[1] == 2000 && fineCounts[2] == 2000 &&
                spatialGridCellHash(fineCounts, 1999, 1999, 1999) == 7999999999LL &&
                grid.cells().size() == 2 && grid.cellCount() == 2 &&
                grid.cells().host(0).cellHash() == 7999999999LL && grid.sortedParticles().host(0).cellHash() == 7999999999LL,
                "two particle rows suffice for eight billion addressable fine cells");
    }

    void checkAxisCellLimit()
    {
        SpatialGridStorage grid;
        SphereStorage spheres;
        addSphere(spheres, 1);
        addSphere(spheres, 2, true);
        const Vec3 upper{65535.75, 65536, 131072};
        grid.build(spheres, {}, upper);
        const auto& mobileLevel = grid.gridLevel(0);
        const auto& fixedLevel = grid.gridLevel(1);
        require(mobileLevel.cellCountsPerAxis[0] == 65535 && mobileLevel.cellCountsPerAxis[1] == 65536 &&
                mobileLevel.cellCountsPerAxis[2] == 65536 &&
                mobileLevel.inverseCellSize == Vec3{65535 / upper.x, 1, 0.5},
                "each axis uses its diameter-based count up to 65536 and its actual inverse width");
        require(fixedLevel.cellCountsPerAxis[0] == 32767 && fixedLevel.cellCountsPerAxis[1] == 32768 &&
                fixedLevel.cellCountsPerAxis[2] == 65536 &&
                fixedLevel.inverseCellSize == Vec3{32767 / upper.x, 0.5, 0.5},
                "the fixed level computes its capped counts from its own diameter");

        SphereStorage fineSpheres;
        addSphere(fineSpheres, 0x1p-1021);
        fineSpheres.host(0).setPosition({8, 8, 8});
        grid.build(fineSpheres, {}, {8, 8, 8});
        launchUpdateParticleGridCellMapping(grid, fineSpheres);
        const auto& fineLevel = grid.gridLevel(0);
        require(fineLevel.cellCountsPerAxis[0] == 65536 && fineLevel.cellCountsPerAxis[1] == 65536 &&
                fineLevel.cellCountsPerAxis[2] == 65536 && fineLevel.inverseCellSize == Vec3{8192, 8192, 8192} &&
                grid.cells().size() == 1 && grid.cells().host(0).cellHash() == (1LL << 48) - 1,
                "a small particle maps to one occupied row at the largest supported hash");
    }

    void checkShortDomainAxes()
    {
        SphereStorage spheres;
        addSphere(spheres, 0.001);
        addSphere(spheres, 0.060);
        SpatialGridStorage grid;
        for (int axis = 0; axis < 3; ++axis)
        {
            for (const Real thickness : {0.0, 0.0005, 0.001, 0.002})
            {
                Vec3 upper{6, 6, 6};
                upper[axis] = thickness;
                grid.build(spheres, {}, upper);
                require(grid.gridLevelCount() == 3 && grid.particleCount(1) == 0, "separated diameters leave an empty band");
                for (int direction = 0; direction < 3; ++direction)
                {
                    const int fineCells = direction == axis ? (thickness == 0.002 ? 2 : 1) : 6000;
                    const int coarseCells = direction == axis ? 1 : 100;
                    require(grid.gridLevel(0).cellCountsPerAxis[direction] == fineCells &&
                            grid.gridLevel(1).cellCountsPerAxis[direction] == 1 &&
                            grid.gridLevel(2).cellCountsPerAxis[direction] == coarseCells,
                            "each level sizes each axis from its physical domain extent and particle diameter");
                }
            }
        }
    }

    void checkCenteredSearchCandidates()
    {
        constexpr int k_cellsPerAxis = 5;
        SphereStorage spheres;
        for (int z = 0; z < k_cellsPerAxis; ++z)
        {
            for (int y = 0; y < k_cellsPerAxis; ++y)
            {
                for (int x = 0; x < k_cellsPerAxis; ++x)
                {
                    addSphere(spheres, 1);
                    spheres.host(spheres.size() - 1).setPosition({x + 0.5, y + 0.5, z + 0.5});
                }
            }
        }
        const Vec3 center{2.5, 2.5, 2.5};
        const Vec3 upper{k_cellsPerAxis, k_cellsPerAxis, k_cellsPerAxis};
        SpatialGridStorage grid;
        grid.build(spheres, {}, upper);
        launchUpdateParticleGridCellMapping(grid, spheres);
        std::vector<int> visits(spheres.size(), 0);
        visitGridCandidates(grid, center, [&](int index)
            {
                ++visits[index];
            }, 0.5, 0);
        // Exactly 3 x 3 x 3 cells intersect the search box inside the surrounding 5 x 5 x 5 grid.
        for (std::size_t index = 0; index < spheres.size(); ++index)
        {
            const Vec3 displacement = spheres.host(index).position() - center;
            const bool inBox = std::abs(displacement.x) <= 1 && std::abs(displacement.y) <= 1 &&
                               std::abs(displacement.z) <= 1;
            require(visits[index] == (inBox ? 1 : 0), "cell-center search visits exactly the 27 candidate cells");
        }
    }

    void checkLevelSets()
    {
        GeometryInput shape;
        shape.setGrid({}, {2, 2, 2}, 10);
        shape.setSignedDistances(std::vector<SignedDistance>(8));
        SurfaceNode node;
        node.setArea(1);
        node.setLocalPosition({0, 3, 4});
        shape.setSurfaceNodes({node});
        GeometryStorage geometries;
        const int geometryIndex = geometries.add(shape);
        LevelSetParticleStorage particles(1);
        particles.host<LevelSetParticle::GeometryIndexField>(0) = geometryIndex;
        particles.host<PointMass::InverseMassField>(0) = 1;
        SpatialGridStorage grid;
        grid.build(particles, geometries, {}, {50, 50, 50});
        require(grid.gridLevelCount() == 1 && grid.gridLevel(0).maximumParticleDiameter == 10 &&
                grid.gridLevel(0).maximumSearchRadius == geometries.geometry(geometryIndex).searchBoundingRadius() &&
                grid.gridLevel(0).maximumSearchRadius > 5 && grid.gridLevel(0).cellCountsPerAxis[0] == 5 &&
                grid.sortedParticles().host(0).particleIndex() == 0, "level-set diameter uses geometry bounding radius");
        particles.host(0).setPosition({50, 50, 50});
        launchUpdateParticleGridCellMapping(grid, particles);
        require(grid.cellCount() == 1 && grid.cells().host(0).cellHash() == 124 &&
                grid.sortedParticles().host(0).cellHash() == 124, "the CPU maps the level-set particle using its geometry-based grid");
        particles.host<LevelSetParticle::GeometryIndexField>(0) = geometryIndex + 1;
        requireException<std::out_of_range>([&]
            {
                grid.build(particles, geometries, {}, {20, 20, 20});
            },
                                            "reject invalid shared geometry row");
        require(grid.maximumBoundary() == Vec3{50, 50, 50}, "invalid level-set grid preserves bounds");

        shape.setSurfaceNodes({});
        particles.host<LevelSetParticle::GeometryIndexField>(0) = geometries.add(shape);
        grid.build(particles, geometries, {}, {50, 50, 50});
        const auto& singleCellLevel = grid.gridLevel(0);
        require(singleCellLevel.maximumParticleDiameter == 0 && singleCellLevel.maximumSearchRadius > 0 &&
                singleCellLevel.cellCountsPerAxis[0] == 1 && singleCellLevel.cellCountsPerAxis[1] == 1 &&
                singleCellLevel.cellCountsPerAxis[2] == 1, "zero surface diameter keeps a single cell with a search radius");
        launchUpdateParticleGridCellMapping(grid, particles);
        require(grid.cellCount() == 1 && grid.cells().host(0).cellHash() == 0 &&
                grid.sortedParticles().host(0).particleIndex() == 0, "a particle with zero surface diameter maps to a single cell");
    }
}

int main()
{
    checkAdaptive();
    checkReconfiguration();
    checkWideSparseGrid();
    checkShortDomainAxes();
    checkAxisCellLimit();
    checkLevelSets();
    checkCenteredSearchCandidates();
}
