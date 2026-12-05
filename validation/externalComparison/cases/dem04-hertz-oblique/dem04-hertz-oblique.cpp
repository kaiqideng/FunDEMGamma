/// @file dem04-hertz-oblique.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem04-hertz-oblique fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem04-hertz-oblique-3d-si.yaml
    CaseSettings configureDem04HertzOblique(ComparisonSolver& solver)
    {
        const CaseSettings settings{"dem04-hertz-oblique",
                                    "LAMMPS",
                                    "PASS",
                                    1e-08,
                                    4217,
                                    {0.0, 0.0, 0.0},
                                    {
                                        {3317, "vz", "sphere", "relative", 2.927848, 0.01},
                                        {3317, "vx", "sphere", "relative", 1.962678784, 0.01},
                                        {3317, "wy", "sphere", "relative", 544.22121599999991, 0.01},
                                    }};

        const int particleMaterial = solver.addParticleMaterial(73644890625.0, 0.25, 0.97999999999999998, 2700.0);
        const int wallMaterial = solver.addParticleMaterial(73644890625.0, 0.25, 0.97999999999999998, 2700.0);

        const std::vector<Vec3> floorSurfaceNodes{
            {-0.10000000000000001, 0.10000000000000001, 0.0},
            {-0.10000000000000001, -0.10000000000000001, 0.0},
            {0.10000000000000001, -0.10000000000000001, 0.0},
            {0.10000000000000001, 0.10000000000000001, 0.0},

        };
        const std::vector<TriangleIndices> floorSurfaceFaces{
            {0, 1, 2},
            {0, 2, 3},

        };
        const auto floorGeometry = preparePlaneWall({0.0, 0.0, 1.0},
                                                    {-0.105, -0.105, -0.105},
                                                    {85, 85, 85},
                                                    floorSurfaceNodes,
                                                    floorSurfaceFaces,
                                                    0.0025000000000000001);

        solver.addSphere("sphere",
                         {0.0, 0.0, 0.0025500000000000002},
                         {2.5068999999999999, 0.0, -2.9876},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.0025000000000000001);
        solver.addWall("floor",
                       floorGeometry,
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       Quaternion{1.0, 0.0, 0.0, 0.0},
                       wallMaterial);

        solver.setContactPair({0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.091999999999999998, 0.0, 0.0},
                              particleMaterial,
                              particleMaterial,
                              false,
                              false);
        solver.setContactPair({0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.091999999999999998, 0.0, 0.0},
                              particleMaterial,
                              wallMaterial,
                              false,
                              false);
        solver.setContactPair({0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.091999999999999998, 0.0, 0.0},
                              wallMaterial,
                              wallMaterial,
                              false,
                              false);

        solver.setDomain({-0.28284271247461906, -0.28284271247461906, -0.28284271247461906},
                         {0.28284271247461906, 0.28284271247461906, 0.28284271247461906});
        return settings;
    }
} // namespace fundem::validation::lammps
