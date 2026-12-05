/// @file dem03-legacy-hertzhistory-wall.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem03-legacy-hertzhistory-wall fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem03-legacy-hertzhistory-wall-3d-si.yaml
    CaseSettings configureDem03LegacyHertzhistoryWall(ComparisonSolver& solver)
    {
        const CaseSettings settings{
            "dem03-legacy-hertzhistory-wall",
            "LAMMPS",
            "PASS",
            1e-08,
            3038,
            {0.0, 0.0, 0.0},
            {
                {2138, "translational_plus_contact_energy", "sphere", "relative", 0.0034842226023719296, 0.01},
            }};

        const int particleMaterial = solver.addParticleMaterial(99999984375.0, 0.25, 1.0, 7000.0);
        const int wallMaterial = solver.addParticleMaterial(99999984375.0, 0.25, 1.0, 7000.0);

        const std::vector<Vec3> floorSurfaceNodes{
            {-0.050000000000000003, 0.050000000000000003, 0.0},
            {-0.050000000000000003, -0.050000000000000003, 0.0},
            {0.050000000000000003, -0.050000000000000003, 0.0},
            {0.050000000000000003, 0.050000000000000003, 0.0},

        };
        const std::vector<TriangleIndices> floorSurfaceFaces{
            {0, 1, 2},
            {0, 2, 3},

        };
        const auto floorGeometry = preparePlaneWall({0.0, 0.0, 1.0},
                                                    {-0.055, -0.055, -0.055},
                                                    {45, 45, 45},
                                                    floorSurfaceNodes,
                                                    floorSurfaceFaces,
                                                    0.0025000000000000001);

        solver.addSphere("sphere",
                         {0.0, 0.0, 0.0025500000000000002},
                         {0.0, 0.0, -3.8999999999999999},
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
                              {0.0, 0.0, 0.0},
                              particleMaterial,
                              particleMaterial,
                              false,
                              false);
        solver.setContactPair(
            {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, particleMaterial, wallMaterial, false, false);
        solver.setContactPair(
            {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, wallMaterial, wallMaterial, false, false);

        solver.setDomain({-0.14142135623730953, -0.14142135623730953, -0.14142135623730953},
                         {0.14142135623730953, 0.14142135623730953, 0.14142135623730953});
        return settings;
    }
} // namespace fundem::validation::lammps
