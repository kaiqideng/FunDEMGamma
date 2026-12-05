/// @file dem13-twist-sds.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem13-twist-sds fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem13-twist-sds-3d-si.yaml
    CaseSettings configureDem13TwistSds(ComparisonSolver& solver)
    {
        const CaseSettings settings{
            "dem13-twist-sds", "LAMMPS", "PASS", 9.9999999999999995e-07, 50000, {0.0, 0.0, -1.0}, {}};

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
                         {0.0, 0.0, 0.0024999998},
                         {0.0, 0.0, 0.0},
                         {0.0, 0.0, 10.0},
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

        solver.setContactPair({1000000.0, 280000.0, 0.0, 40000.0},
                              {0.0, 0.0, 0.0, 0.040000000000000001},
                              {0.5, 0.0, 0.02},
                              sphereMaterial,
                              wallMaterial,
                              true,
                              true);

        solver.setDomain({-0.14142135623730953, -0.14142135623730953, -0.14267135623730953},
                         {0.14142135623730953, 0.14142135623730953, 0.14267135623730953});
        return settings;
    }
} // namespace fundem::validation::lammps
