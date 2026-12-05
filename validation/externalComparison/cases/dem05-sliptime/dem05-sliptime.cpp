/// @file dem05-sliptime.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem05-sliptime fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem05-sliptime-3d-si.yaml
    CaseSettings configureDem05Sliptime(ComparisonSolver& solver)
    {
        const CaseSettings settings{"dem05-sliptime",
                                    "LAMMPS",
                                    "PASS",
                                    1.0000000000000001e-05,
                                    100000,
                                    {0.0, 0.0, -1.0},
                                    {
                                        {40000, "vx", "sphere", "relative", 1.2399999999998963, 0.01},
                                        {40000, "wy", "sphere", "relative", 160.00000000010371, 0.01},
                                    }};

        const int particleMaterial = solver.addParticleMaterial(10000.0, 0.25, 1.0, 2700.0);
        const int wallMaterial = solver.addParticleMaterial(10000.0, 0.25, 1.0, 2700.0);

        const std::vector<Vec3> floorSurfaceNodes{
            {-2.0, 2.0, 0.0},
            {-2.0, -2.0, 0.0},
            {2.0, -2.0, 0.0},
            {2.0, 2.0, 0.0},

        };
        const std::vector<TriangleIndices> floorSurfaceFaces{
            {0, 1, 2},
            {0, 2, 3},

        };
        const auto floorGeometry = preparePlaneWall({0.0, 0.0, 1.0},
                                                    {-2.1000000000000001, -2.1000000000000001, -2.1000000000000001},
                                                    {85, 85, 85},
                                                    floorSurfaceNodes,
                                                    floorSurfaceFaces,
                                                    0.050000000000000003);

        const std::vector<Vec3> roofSurfaceNodes{
            {-2.0, -2.0, 0.0},
            {-2.0, 2.0, 0.0},
            {2.0, 2.0, 0.0},
            {2.0, -2.0, 0.0},

        };
        const std::vector<TriangleIndices> roofSurfaceFaces{
            {0, 1, 2},
            {0, 2, 3},

        };
        const auto roofGeometry = preparePlaneWall({0.0, 0.0, -1.0},
                                                   {-2.1000000000000001, -2.1000000000000001, -2.1000000000000001},
                                                   {85, 85, 85},
                                                   roofSurfaceNodes,
                                                   roofSurfaceFaces,
                                                   0.050000000000000003);

        solver.addSphere("sphere",
                         {0.0, 0.0, 0.002499982},
                         {1.3999999999999999, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.0025000000000000001);
        solver.addWall("floor",
                       floorGeometry,
                       {0.69999999999999996, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       Quaternion{1.0, 0.0, 0.0, 0.0},
                       wallMaterial);
        solver.addWall("roof",
                       roofGeometry,
                       {0.69999999999999996, 0.0, 1.0},
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       Quaternion{1.0, 0.0, 0.0, 0.0},
                       wallMaterial);

        solver.setContactPair({10000.0, 2800.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.40000000000000002, 0.0, 0.0},
                              particleMaterial,
                              particleMaterial,
                              true,
                              false);
        solver.setContactPair({10000.0, 2800.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.40000000000000002, 0.0, 0.0},
                              particleMaterial,
                              wallMaterial,
                              true,
                              false);
        solver.setContactPair({10000.0, 2800.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.40000000000000002, 0.0, 0.0},
                              wallMaterial,
                              wallMaterial,
                              true,
                              false);

        solver.setDomain({-4.9568542494923804, -5.6568542494923806, -6.1568542494923806},
                         {6.3568542494923808, 5.6568542494923806, 7.1568542494923797});
        return settings;
    }
} // namespace fundem::validation::lammps
