/// @file dem10-stack.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem10-stack fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem10-stack-3d-si.yaml
    CaseSettings configureDem10Stack(ComparisonSolver& solver)
    {
        const CaseSettings settings{
            "dem10-stack", "LAMMPS", "PASS", 1.9999999999999999e-06, 10000, {0.0, 0.0, -9.8100000000000005}, {}};

        const int lowerMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 1.0, 20000.0);
        const int upperMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 1.0, 10000.0);
        const int wallMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 1.0, 20000.0);

        const std::vector<Vec3> floorSurfaceNodes{
            {-0.0050000000000000001, 0.0050000000000000001, 0.0},
            {-0.0050000000000000001, -0.0050000000000000001, 0.0},
            {0.0050000000000000001, -0.0050000000000000001, 0.0},
            {0.0050000000000000001, 0.0050000000000000001, 0.0},

        };
        const std::vector<TriangleIndices> floorSurfaceFaces{
            {0, 1, 2},
            {0, 2, 3},

        };
        const auto floorGeometry =
            preparePlaneWall({0.0, 0.0, 1.0},
                             {-0.0060000000000000001, -0.0060000000000000001, -0.0060000000000000001},
                             {25, 25, 25},
                             floorSurfaceNodes,
                             floorSurfaceFaces,
                             0.00050000000000000001);

        const std::vector<Vec3> roofSurfaceNodes{
            {-0.0050000000000000001, -0.0050000000000000001, 0.0},
            {-0.0050000000000000001, 0.0050000000000000001, 0.0},
            {0.0050000000000000001, 0.0050000000000000001, 0.0},
            {0.0050000000000000001, -0.0050000000000000001, 0.0},

        };
        const std::vector<TriangleIndices> roofSurfaceFaces{
            {0, 1, 2},
            {0, 2, 3},

        };
        const auto roofGeometry =
            preparePlaneWall({0.0, 0.0, -1.0},
                             {-0.0060000000000000001, -0.0060000000000000001, -0.0060000000000000001},
                             {25, 25, 25},
                             roofSurfaceNodes,
                             roofSurfaceFaces,
                             0.00050000000000000001);

        solver.addSphere("lower",
                         {0.0, 0.0, 0.00044999999999999999},
                         {0.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         lowerMaterial,
                         0.00050000000000000001);
        solver.addSphere("upper",
                         {0.0, 0.0, 0.0013500000000000001},
                         {0.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         upperMaterial,
                         0.00050000000000000001);
        solver.addWall("floor",
                       floorGeometry,
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       Quaternion{1.0, 0.0, 0.0, 0.0},
                       wallMaterial);
        solver.addWall("roof",
                       roofGeometry,
                       {0.0, 0.0, 0.0018},
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       Quaternion{1.0, 0.0, 0.0, 0.0},
                       wallMaterial);

        solver.setContactPair(
            {1000.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, lowerMaterial, lowerMaterial, true, false);
        solver.setContactPair(
            {1000.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, lowerMaterial, upperMaterial, true, false);
        solver.setContactPair(
            {1000.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, lowerMaterial, wallMaterial, true, false);
        solver.setContactPair(
            {1000.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, upperMaterial, upperMaterial, true, false);
        solver.setContactPair(
            {1000.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, upperMaterial, wallMaterial, true, false);
        solver.setContactPair(
            {1000.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, wallMaterial, wallMaterial, true, false);

        solver.setDomain({-0.014142135623730952, -0.014142135623730952, -0.016104135623730954},
                         {0.014142135623730952, 0.014142135623730952, 0.01790413562373095});
        return settings;
    }
} // namespace fundem::validation::lammps
