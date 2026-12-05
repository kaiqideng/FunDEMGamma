/// @file dem01-hooke-2d-lj.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem01-hooke-2d-lj fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/f9720ce2d176d615495d1d6c31349b1f71be1c73/unittest/granular/tests/dem01-hooke-2d-lj.yaml
    CaseSettings configureDem01Hooke2dLj(ComparisonSolver& solver)
    {
        const CaseSettings settings{"dem01-hooke-2d-lj", "LAMMPS", "PASS", 0.0001, 1447, {0.0, 0.0, 0.0}, {}};

        const int sphereMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 0.5, 1.0);

        solver.addSphere("left",
                         {-0.55000000000000004, 0.0, 0.0},
                         {1.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         sphereMaterial,
                         0.5);
        solver.addSphere("right",
                         {0.55000000000000004, 0.0, 0.0},
                         {-1.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         sphereMaterial,
                         0.5);

        solver.setContactPair({10000.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0},
                              sphereMaterial,
                              sphereMaterial,
                              true,
                              false);

        solver.setDomain({-1.6947000000000001, -1.0, -1.0}, {1.6947000000000001, 1.0, 1.0});
        return settings;
    }
} // namespace fundem::validation::lammps
