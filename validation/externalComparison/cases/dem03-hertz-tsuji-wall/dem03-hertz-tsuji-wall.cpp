/// @file dem03-hertz-tsuji-wall.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem03-hertz-tsuji-wall fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem03-hertz-tsuji-wall-3d-si.yaml
    CaseSettings configureDem03HertzTsujiWall(ComparisonSolver& solver)
    {
        const CaseSettings settings{"dem03-hertz-tsuji-wall",
                                    "LAMMPS",
                                    "PASS",
                                    1e-08,
                                    7000,
                                    {0.0, 0.0, 0.0},
                                    {
                                        {7000, "vx", "sphere", "relative", -1.0, 0.0050000000000000001},
                                    }};

        const int particleMaterial =
            solver.addParticleMaterial(70000000000.0, 0.33000000000000002, 0.49991645217278552, 2700.0);
        const int wallMaterial =
            solver.addParticleMaterial(70000000000.0, 0.33000000000000002, 0.49991645217278552, 2700.0);

        const std::vector<Vec3> wallSurfaceNodes{
            {0.0, 0.050000000000000003, -0.050000000000000003},
            {0.0, -0.050000000000000003, -0.050000000000000003},
            {0.0, -0.050000000000000003, 0.050000000000000003},
            {0.0, 0.050000000000000003, 0.050000000000000003},

        };
        const std::vector<TriangleIndices> wallSurfaceFaces{
            {0, 1, 2},
            {0, 2, 3},

        };
        const auto wallGeometry = preparePlaneWall({-1.0, 0.0, 0.0},
                                                   {-0.055, -0.055, -0.055},
                                                   {45, 45, 45},
                                                   wallSurfaceNodes,
                                                   wallSurfaceFaces,
                                                   0.0025000000000000001);

        solver.addSphere("sphere",
                         {-0.0025999999999999999, 0.0, 0.0},
                         {2.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.0025000000000000001);
        solver.addWall("wall",
                       wallGeometry,
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       Quaternion{1.0, 0.0, 0.0, 0.0},
                       wallMaterial);

        solver.setContactPair({0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.40000000000000002, 0.0, 0.0},
                              particleMaterial,
                              particleMaterial,
                              false,
                              false);
        solver.setContactPair({0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.40000000000000002, 0.0, 0.0},
                              particleMaterial,
                              wallMaterial,
                              false,
                              false);
        solver.setContactPair({0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.40000000000000002, 0.0, 0.0},
                              wallMaterial,
                              wallMaterial,
                              false,
                              false);

        solver.setDomain({-0.14142135623730953, -0.14142135623730953, -0.14142135623730953},
                         {0.14142135623730953, 0.14142135623730953, 0.14142135623730953});
        return settings;
    }
} // namespace fundem::validation::lammps
