/// @file dem05-hookehistory-slip.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem05-hookehistory-slip fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/f9720ce2d176d615495d1d6c31349b1f71be1c73/unittest/granular/tests/dem05-hookehistory-slip-3d-si.yaml
    CaseSettings configureDem05HookehistorySlip(ComparisonSolver& solver)
    {
        const CaseSettings settings{
            "dem05-hookehistory-slip", "LAMMPS", "PASS", 1.0000000000000001e-05, 75000, {0.0, 0.0, -1.0}, {}};

        const int sphereMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 1.0, 2700.0);
        const int wallMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 1.0, 2700.0);

        const std::vector<Vec3> wallSurfaceNodes{
            {-0.75, 0.75, 0.0},
            {-0.75, -0.75, 0.0},
            {0.75, -0.75, 0.0},
            {0.75, 0.75, 0.0},

        };
        const std::vector<TriangleIndices> wallSurfaceFaces{
            {0, 1, 2},
            {0, 2, 3},

        };
        const auto wallGeometry = preparePlaneWall({0.0, 0.0, 1.0},
                                                   {-0.85000000000000009, -0.85000000000000009, -0.85000000000000009},
                                                   {35, 35, 35},
                                                   wallSurfaceNodes,
                                                   wallSurfaceFaces,
                                                   0.050000000000000003);

        solver.addSphere("sphere",
                         {0.0, 0.0, 0.002499982},
                         {1.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         sphereMaterial,
                         0.0025000000000000001);
        solver.addWall("wall",
                       wallGeometry,
                       {0.29999999999999999, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       Quaternion{1.0, 0.0, 0.0, 0.0},
                       wallMaterial);

        solver.setContactPair({10000.0, 2800.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.40000000000000002, 0.0, 0.0},
                              sphereMaterial,
                              wallMaterial,
                              true,
                              false);

        solver.setDomain({-1.8213203435596428, -2.1213203435596428, -2.4025703435596428},
                         {2.4213203435596427, 2.1213203435596428, 2.4025703435596428});
        return settings;
    }
} // namespace fundem::validation::lammps
