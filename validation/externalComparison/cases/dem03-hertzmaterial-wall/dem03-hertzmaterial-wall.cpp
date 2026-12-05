/// @file dem03-hertzmaterial-wall.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem03-hertzmaterial-wall fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/f9720ce2d176d615495d1d6c31349b1f71be1c73/unittest/granular/tests/dem03-hertzmaterial-wall-3d-si.yaml
    CaseSettings configureDem03HertzmaterialWall(ComparisonSolver& solver)
    {
        const CaseSettings settings{"dem03-hertzmaterial-wall", "LAMMPS", "PASS", 1e-08, 3038, {0.0, 0.0, 0.0}, {}};

        const int sphereMaterial = solver.addParticleMaterial(100000000000.0, 0.25, 1.0, 7000.0);
        const int wallMaterial = solver.addParticleMaterial(100000000000.0, 0.25, 1.0, 7000.0);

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
        const auto wallGeometry = preparePlaneWall({0.0, 0.0, 1.0},
                                                   {-0.055, -0.055, -0.055},
                                                   {45, 45, 45},
                                                   wallSurfaceNodes,
                                                   wallSurfaceFaces,
                                                   0.0025000000000000001);

        solver.addSphere("sphere",
                         {0.0, 0.0, 0.0025500000000000002},
                         {0.0, 0.0, -3.8999999999999999},
                         {0.0, 0.0, 0.0},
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

        solver.setContactPair(
            {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, sphereMaterial, wallMaterial, false, false);

        solver.setDomain({-0.14142135623730953, -0.14142135623730953, -0.14142135623730953},
                         {0.14142135623730953, 0.14142135623730953, 0.14142135623730953});
        return settings;
    }
} // namespace fundem::validation::lammps
