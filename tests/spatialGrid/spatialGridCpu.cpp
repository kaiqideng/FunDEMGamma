/// @file spatialGridCpu.cpp
#include "execution/cpu/contactSearch.h"
#include "execution/cpu/updateParticleSpatialGridCellMapping.h"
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
        SpatialGridStorage spatialGrid;
        SphereStorage spheres;
        addSphere(spheres, 8, true);
        addSphere(spheres, 64);
        addSphere(spheres, 1);
        addSphere(spheres, 6);
        addSphere(spheres, 2);
        spatialGrid.build(spheres, {}, upper);
        require(spatialGrid.gridLevelCount() == 4, "three size bands followed by a fixed level");
        require(spatialGrid.gridLevel(0).sortedParticleRowBegin_ == 0 &&
                    spatialGrid.gridLevel(0).sortedParticleRowEnd_ == 2 &&
                    spatialGrid.gridLevel(1).sortedParticleRowBegin_ == 2 &&
                    spatialGrid.gridLevel(1).sortedParticleRowEnd_ == 3 &&
                    spatialGrid.gridLevel(2).sortedParticleRowBegin_ == 3 &&
                    spatialGrid.gridLevel(2).sortedParticleRowEnd_ == 4 &&
                    spatialGrid.gridLevel(3).sortedParticleRowBegin_ == 4 &&
                    spatialGrid.gridLevel(3).sortedParticleRowEnd_ == 5 &&
                    spatialGrid.gridLevel(3).isFixedParticleGridLevel_,
                "diameter and mass assignment");
        const int largestDiameters[]{2, 6, 64, 8};
        const int expectedAxisCounts[]{32, 10, 1, 8};
        for (int spatialGridLevelIndex = 0; spatialGridLevelIndex < spatialGrid.gridLevelCount();
             ++spatialGridLevelIndex)
        {
            const auto& spatialGridLevel = spatialGrid.gridLevel(spatialGridLevelIndex);
            require(spatialGridLevel.maximumParticleDiameter_ == largestDiameters[spatialGridLevelIndex],
                    "each level records its largest particle diameter");
            for (int axis = 0; axis < 3; ++axis)
            {
                require(spatialGridLevel.cellCountsPerAxis_[axis] == expectedAxisCounts[spatialGridLevelIndex] &&
                        spatialGridLevel.inverseCellSize_[axis] == expectedAxisCounts[spatialGridLevelIndex] / 64.0,
                        "each level sizes its cells from its actual largest diameter");
            }
        }
        const SortedGridParticleStorage& entries = spatialGrid.sortedParticles();
        const GridCellStorage& spatialCells = spatialGrid.cells();
        const int originalIndices[]{2, 4, 3, 1, 0};
        for (int row = 0; row < 5; ++row)
        {
            require(entries.host(row).particleIndex() == originalIndices[row] &&
                    entries.host(row).cellHash() == -1, "initialization groups original particle indices by level and leaves cell hashes unassigned");
        }
        require(spatialGrid.cellCount() == 0 && spatialCells.size() == 5 && spatialCells.host(0).cellHash() == -1,
                "sparse cells reserve one row per particle");
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        require(spatialGrid.cellCount() == 4 && spatialGrid.cellCount(0) == 1 &&
                    spatialGrid.cells().host(0).cellHash() == 0 &&
                    spatialGrid.cells().host(0).sortedParticleRowBegin() == 0 &&
                    spatialGrid.cells().host(0).sortedParticleRowEnd() == 2 &&
                    spatialGrid.cells().host(1).cellHash() == -1,
                "the CPU mapping update publishes occupied cells within their reserved levels");
        requireException<std::out_of_range>([&]
            {
                spatialGrid.gridLevel(spatialGrid.gridLevelCount());
            }, "reject inactive level");

        SphereStorage thresholdSpheres;
        addSphere(thresholdSpheres, 1);
        addSphere(thresholdSpheres, 4);
        spatialGrid.build(thresholdSpheres, {}, upper);
        require(spatialGrid.gridLevelCount() == 1, "diameter ratio four uses one band");
        thresholdSpheres.host<Sphere::RadiusField>(1) = 8;
        spatialGrid.build(thresholdSpheres, {}, upper);
        require(spatialGrid.gridLevelCount() == 2, "diameter ratio sixteen uses two bands");

        addSphere(thresholdSpheres, 4);
        addSphere(thresholdSpheres, 64);
        spatialGrid.build(thresholdSpheres, {}, upper);
        require(spatialGrid.particleCount(0) == 2 && spatialGrid.particleCount(1) == 1 &&
                    spatialGrid.particleCount(2) == 1 && spatialGrid.sortedParticles().host(1).particleIndex() == 2 &&
                    spatialGrid.sortedParticles().host(2).particleIndex() == 1,
                "diameters equal to internal band limits remain in the lower band");

        SphereStorage separatedSizes;
        addSphere(separatedSizes, 1);
        addSphere(separatedSizes, 64);
        spatialGrid.build(separatedSizes, {}, upper);
        const auto& emptyLevel = spatialGrid.gridLevel(1);
        require(spatialGrid.particleCount(1) == 0 && emptyLevel.maximumParticleDiameter_ == 0 &&
                emptyLevel.cellCountsPerAxis_[0] == 1 && emptyLevel.cellCountsPerAxis_[1] == 1 &&
                emptyLevel.cellCountsPerAxis_[2] == 1, "empty size band has a single cell");
        require(findFirstSpatialGridLevelIndex(spatialGrid, 0.5) == 0 &&
                    findFirstSpatialGridLevelIndex(spatialGrid, 32) == 2,
                "mobile sphere search starts in its assigned band across an empty level");

        SphereStorage fixedSpheres;
        addSphere(fixedSpheres, 6, true);
        spatialGrid.build(fixedSpheres, {}, {});
        require(spatialGrid.gridLevelCount() == 1 && spatialGrid.gridLevel(0).isFixedParticleGridLevel_ &&
                spatialGrid.maximumBoundary() == Vec3{6, 6, 6}, "fixed-only grid expands collapsed axes");
        SphereStorage empty;
        spatialGrid.build(empty, {}, {});
        require(spatialGrid.gridLevelCount() == 1 && spatialGrid.particleCount() == 0 && spatialGrid.cellCount() == 0 &&
                spatialGrid.gridLevel(0).maximumParticleDiameter_ == 0, "empty adaptive grid");
    }

    void checkReconfiguration()
    {
        SpatialGridStorage spatialGrid;
        SphereStorage spheres;
        addSphere(spheres, 2);
        addSphere(spheres, 5);
        spheres.host(0).setPosition({12, 8, 0});
        spatialGrid.build(spheres, {}, {16, 10, 0});
        const auto& spatialGridLevel = spatialGrid.gridLevel(0);
        require(spatialGrid.gridLevelCount() == 1 && spatialGrid.maximumBoundary() == Vec3{16, 10, 5} &&
                    spatialGridLevel.cellCountsPerAxis_[0] == 3 && spatialGridLevel.cellCountsPerAxis_[1] == 2 &&
                    spatialGridLevel.cellCountsPerAxis_[2] == 1 &&
                    spatialGridLevel.inverseCellSize_ == Vec3{3.0 / 16, 0.2, 0.2} &&
                    spatialGridLevel.maximumParticleDiameter_ == 5,
                "the largest diameter sets cell widths and expands collapsed axes");
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        require(spatialGrid.cellCount() == 2 && spatialGrid.cells().host(1).cellHash() == 5 &&
                    spatialGrid.sortedParticles().host(0).particleIndex() == 1,
                "the CPU mapping update sorts particles into occupied cells");

        const Real infinity = std::numeric_limits<Real>::infinity();
        requireException<std::invalid_argument>([&]
            {
                spatialGrid.build(spheres, {}, {1, infinity, 1});
            },
                                                "reject nonfinite boundary");
        requireException<std::invalid_argument>([&]
            {
                spatialGrid.build(spheres, {}, {3, 4, -1});
            },
                                                "reject reversed bounds");
        require(spatialGrid.cellCount() == 2 && spatialGrid.minimumBoundary() == Vec3::zero() &&
                    spatialGrid.maximumBoundary() == Vec3{16, 10, 5} && spatialGrid.cells().host(1).cellHash() == 5 &&
                    spatialGrid.sortedParticles().host(0).particleIndex() == 1,
                "invalid grid initialization preserves the previous particle mapping");

        spheres.host<Sphere::RadiusField>(1) = 1;
        spatialGrid.build(spheres, {}, {16, 10, 0});
        require(spatialGrid.gridLevel(0).maximumParticleDiameter_ == 2 && spatialGrid.maximumBoundary().z == 2 &&
                    spatialGrid.gridLevel(0).cellCountsPerAxis_[0] == 8 &&
                    spatialGrid.gridLevel(0).cellCountsPerAxis_[1] == 5 && spatialGrid.cellCount() == 0,
                "reconfiguration updates dimensions and clears previous occupied ranges");
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        require(spatialGrid.cells().host(1).cellHash() == 38,
                "the next mapping update hashes positions using the new cell widths");

        spheres.host(0).setPosition({});
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        require(spatialGrid.gridLevelCount() == 1 && spatialGrid.gridLevel(0).inverseCellSize_ == Vec3{0.5, 0.5, 0.5} &&
                spatialGrid.cellCount() == 1 && spatialGrid.cells().host(0).cellHash() == 0 &&
                spatialGrid.cells().host(0).sortedParticleRowEnd() == 2,
                "moving a sphere changes its cell mapping within the initialized grid dimensions");

        SphereStorage oneSphere;
        constexpr Real k_smallDiameter = 0x1p-41;
        addSphere(oneSphere, k_smallDiameter);
        const Vec3 smallDomain = 4 * k_smallDiameter * Vec3::one();
        spatialGrid.build(oneSphere, {}, smallDomain);
        require(spatialGrid.gridLevel(0).cellCountsPerAxis_[0] == 4 &&
                spatialGrid.gridLevel(0).maximumParticleDiameter_ == k_smallDiameter,
                "small positive diameter sizes the grid");
    }

    void checkWideSparseSpatialGrid()
    {
        SphereStorage spheres;
        addSphere(spheres, 0.001);
        addSphere(spheres, 0.064);
        spheres.host(0).setPosition({1.9995, 1.9995, 1.9995});
        SpatialGridStorage spatialGrid;
        spatialGrid.build(spheres, {}, {2, 2, 2});
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        const auto& fineCounts = spatialGrid.gridLevel(0).cellCountsPerAxis_;
        require(fineCounts[0] == 2000 && fineCounts[1] == 2000 && fineCounts[2] == 2000 &&
                    spatialGridCellHash(fineCounts, 1999, 1999, 1999) == 7999999999LL &&
                    spatialGrid.cells().size() == 2 && spatialGrid.cellCount() == 2 &&
                    spatialGrid.cells().host(0).cellHash() == 7999999999LL &&
                    spatialGrid.sortedParticles().host(0).cellHash() == 7999999999LL,
                "two particle rows suffice for eight billion addressable fine cells");
    }

    void checkSpatialCellCountLimit()
    {
        SpatialGridStorage spatialGrid;
        SphereStorage spheres;
        addSphere(spheres, 1);
        addSphere(spheres, 2, true);
        const Vec3 upper{65535.75, 65536, 131072};
        spatialGrid.build(spheres, {}, upper);
        const auto& mobileLevel = spatialGrid.gridLevel(0);
        const auto& fixedLevel = spatialGrid.gridLevel(1);
        require(mobileLevel.cellCountsPerAxis_[0] == 65535 && mobileLevel.cellCountsPerAxis_[1] == 65536 &&
                mobileLevel.cellCountsPerAxis_[2] == 65536 &&
                mobileLevel.inverseCellSize_ == Vec3{65535 / upper.x, 1, 0.5},
                "each axis uses its diameter-based count up to 65536 and its actual inverse width");
        require(fixedLevel.cellCountsPerAxis_[0] == 32767 && fixedLevel.cellCountsPerAxis_[1] == 32768 &&
                fixedLevel.cellCountsPerAxis_[2] == 65536 &&
                fixedLevel.inverseCellSize_ == Vec3{32767 / upper.x, 0.5, 0.5},
                "the fixed level computes its capped counts from its own diameter");

        SphereStorage fineSpheres;
        addSphere(fineSpheres, 0x1p-1021);
        fineSpheres.host(0).setPosition({8, 8, 8});
        spatialGrid.build(fineSpheres, {}, {8, 8, 8});
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, fineSpheres);
        const auto& fineLevel = spatialGrid.gridLevel(0);
        require(fineLevel.cellCountsPerAxis_[0] == 65536 && fineLevel.cellCountsPerAxis_[1] == 65536 &&
                fineLevel.cellCountsPerAxis_[2] == 65536 && fineLevel.inverseCellSize_ == Vec3{8192, 8192, 8192} &&
                spatialGrid.cells().size() == 1 && spatialGrid.cells().host(0).cellHash() == (1LL << 48) - 1,
                "a small particle maps to one occupied row at the largest supported hash");
    }

    void checkShortDomainAxes()
    {
        SphereStorage spheres;
        addSphere(spheres, 0.001);
        addSphere(spheres, 0.060);
        SpatialGridStorage spatialGrid;
        for (int axis = 0; axis < 3; ++axis)
        {
            for (const Real thickness : {0.0, 0.0005, 0.001, 0.002})
            {
                Vec3 upper{6, 6, 6};
                upper[axis] = thickness;
                spatialGrid.build(spheres, {}, upper);
                require(spatialGrid.gridLevelCount() == 3 && spatialGrid.particleCount(1) == 0,
                        "separated diameters leave an empty band");
                for (int direction = 0; direction < 3; ++direction)
                {
                    const int fineSpatialCells = direction == axis ? (thickness == 0.002 ? 2 : 1) : 6000;
                    const int coarseSpatialCells = direction == axis ? 1 : 100;
                    require(spatialGrid.gridLevel(0).cellCountsPerAxis_[direction] == fineSpatialCells &&
                            spatialGrid.gridLevel(1).cellCountsPerAxis_[direction] == 1 &&
                            spatialGrid.gridLevel(2).cellCountsPerAxis_[direction] == coarseSpatialCells,
                            "each level sizes each axis from its physical domain extent and particle diameter");
                }
            }
        }
    }

    void checkCenteredSearchCandidates()
    {
        constexpr int k_spatialCellsPerAxis = 5;
        SphereStorage spheres;
        for (int z = 0; z < k_spatialCellsPerAxis; ++z)
        {
            for (int y = 0; y < k_spatialCellsPerAxis; ++y)
            {
                for (int x = 0; x < k_spatialCellsPerAxis; ++x)
                {
                    addSphere(spheres, 1);
                    spheres.host(spheres.size() - 1).setPosition({x + 0.5, y + 0.5, z + 0.5});
                }
            }
        }
        const Vec3 center{2.5, 2.5, 2.5};
        const Vec3 upper{k_spatialCellsPerAxis, k_spatialCellsPerAxis, k_spatialCellsPerAxis};
        SpatialGridStorage spatialGrid;
        spatialGrid.build(spheres, {}, upper);
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        std::vector<int> visits(spheres.size(), 0);
        visitGridCandidates(spatialGrid, center, [&](int index)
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
        shape.setSignedDistances(std::vector<Real>(8));
        SurfaceNode node;
        node.setArea(1);
        node.setLocalPosition({0, 3, 4});
        shape.setSurfaceNodes({node});
        GeometryStorage geometries;
        const int geometryIndex = geometries.add(shape);
        LevelSetParticleStorage particles(1);
        particles.host<LevelSetParticle::GeometryIndexField>(0) = geometryIndex;
        particles.host<PointMass::InverseMassField>(0) = 1;
        SpatialGridStorage spatialGrid;
        spatialGrid.build(particles, geometries, {}, {50, 50, 50});
        require(spatialGrid.gridLevelCount() == 1 && spatialGrid.gridLevel(0).maximumParticleDiameter_ == 10 &&
                    spatialGrid.gridLevel(0).maximumSearchRadius_ ==
                        geometries.geometry(geometryIndex).searchBoundingRadius() &&
                    spatialGrid.gridLevel(0).maximumSearchRadius_ > 5 &&
                    spatialGrid.gridLevel(0).cellCountsPerAxis_[0] == 5 &&
                    spatialGrid.sortedParticles().host(0).particleIndex() == 0,
                "level-set diameter uses geometry bounding radius");
        particles.host(0).setPosition({50, 50, 50});
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, particles);
        require(spatialGrid.cellCount() == 1 && spatialGrid.cells().host(0).cellHash() == 124 &&
                    spatialGrid.sortedParticles().host(0).cellHash() == 124,
                "the CPU maps the level-set particle using its geometry-based grid");
        particles.host<LevelSetParticle::GeometryIndexField>(0) = geometryIndex + 1;
        requireException<std::out_of_range>([&]
            {
                spatialGrid.build(particles, geometries, {}, {20, 20, 20});
            },
                                            "reject invalid shared geometry row");
        require(spatialGrid.maximumBoundary() == Vec3{50, 50, 50}, "invalid level-set grid preserves bounds");

        shape.setSurfaceNodes({});
        particles.host<LevelSetParticle::GeometryIndexField>(0) = geometries.add(shape);
        spatialGrid.build(particles, geometries, {}, {50, 50, 50});
        const auto& singleCellSpatialGridLevel = spatialGrid.gridLevel(0);
        require(singleCellSpatialGridLevel.maximumParticleDiameter_ == 0 &&
                    singleCellSpatialGridLevel.maximumSearchRadius_ > 0 &&
                    singleCellSpatialGridLevel.cellCountsPerAxis_[0] == 1 &&
                    singleCellSpatialGridLevel.cellCountsPerAxis_[1] == 1 &&
                    singleCellSpatialGridLevel.cellCountsPerAxis_[2] == 1,
                "zero surface diameter keeps a single cell with a search radius");
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, particles);
        require(spatialGrid.cellCount() == 1 && spatialGrid.cells().host(0).cellHash() == 0 &&
                    spatialGrid.sortedParticles().host(0).particleIndex() == 0,
                "a particle with zero surface diameter maps to a single cell");
    }
}

int main()
{
    checkAdaptive();
    checkReconfiguration();
    checkWideSparseSpatialGrid();
    checkShortDomainAxes();
    checkSpatialCellCountLimit();
    checkLevelSets();
    checkCenteredSearchCandidates();
}
