/// @file dem07-hooke-rolling.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem07-hooke-rolling fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/f9720ce2d176d615495d1d6c31349b1f71be1c73/unittest/granular/tests/dem07-hooke-rolling-3d-si.yaml
    CaseSettings configureDem07HookeRolling(ComparisonSolver& solver)
    {
        const CaseSettings settings{
            "dem07-hooke-rolling", "LAMMPS", "PASS", 9.9999999999999995e-07, 10000, {0.0, 0.0, -1.0}, {}};

        const int sphereMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 1.0, 2700.0);
        const int wallMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 1.0, 2700.0);

        const std::vector<Vec3> wallSurfaceNodes{
            {-0.050000000000000003, 0.050000000000000003, 0.0},
            {-0.050000000000000003, -0.050000000000000003, 0.0},
            {0.050000000000000003, -0.050000000000000003, 0.0},
            {0.050000000000000003, 0.050000000000000003, 0.0},

        };
        const std::vector<TriangleIndices> wallSurfaceFaces{
            {0, 1, 2},
            {0, 2, 3},

        };
        const auto wallGeometry =
            preparePlaneWall({0.0, 0.0, 1.0},
                             {-0.059999999999999998, -0.059999999999999998, -0.059999999999999998},
                             {25, 25, 25},
                             wallSurfaceNodes,
                             wallSurfaceFaces,
                             0.0050000000000000001);

        solver.addSphere("sphere",
                         {0.0, 0.0, 0.002499982},
                         {0.0, 0.0, 0.0},
                         {0.0, 1.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         sphereMaterial,
                         0.0025000000000000001);
        solver.addWall("wall",
                       wallGeometry,
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       Quaternion{1.0, 0.0, 0.0, 0.0},
                       wallMaterial);

        solver.setContactPair({10000.0, 0.0, 10000.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.050000000000000003, 0.0},
                              sphereMaterial,
                              wallMaterial,
                              true,
                              false);

        solver.setDomain({-0.14142135623730953, -0.14142135623730953, -0.14147135623730953},
                         {0.14142135623730953, 0.14142135623730953, 0.14147135623730953});
        return settings;
    }
} // namespace fundem::validation::lammps
