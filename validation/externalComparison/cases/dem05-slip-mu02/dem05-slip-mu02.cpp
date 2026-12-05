/// @file dem05-slip-mu02.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem05-slip-mu02 fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/f9720ce2d176d615495d1d6c31349b1f71be1c73/unittest/granular/tests/dem05-slip-mu02-3d-si.yaml
    CaseSettings configureDem05SlipMu02(ComparisonSolver& solver)
    {
        const CaseSettings settings{
            "dem05-slip-mu02", "LAMMPS", "FAIL", 1.0000000000000001e-05, 150000, {0.0, 0.0, -1.0}, {}};

        const int sphereMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 1.0, 2700.0);
        const int wallMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 1.0, 2700.0);

        const std::vector<Vec3> wallSurfaceNodes{
            {-1.5, 1.5, 0.0},
            {-1.5, -1.5, 0.0},
            {1.5, -1.5, 0.0},
            {1.5, 1.5, 0.0},

        };
        const std::vector<TriangleIndices> wallSurfaceFaces{
            {0, 1, 2},
            {0, 2, 3},

        };
        const auto wallGeometry = preparePlaneWall({0.0, 0.0, 1.0},
                                                   {-1.6000000000000001, -1.6000000000000001, -1.6000000000000001},
                                                   {65, 65, 65},
                                                   wallSurfaceNodes,
                                                   wallSurfaceFaces,
                                                   0.050000000000000003);

        solver.addSphere("sphere",
                         {0.0, 0.0, 0.0024393000000000001},
                         {1.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         sphereMaterial,
                         0.0025000000000000001);
        solver.addWall("wall",
                       wallGeometry,
                       {0.65000000000000002, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       Quaternion{1.0, 0.0, 0.0, 0.0},
                       wallMaterial);

        solver.setContactPair({0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.20000000000000001, 0.0, 0.0},
                              sphereMaterial,
                              wallMaterial,
                              false,
                              false);

        solver.setDomain({-3.6238203435596432, -4.2426406871192857, -5.3676406871192857},
                         {4.892640687119286, 4.2426406871192857, 5.3676406871192857});
        return settings;
    }
} // namespace fundem::validation::lammps
