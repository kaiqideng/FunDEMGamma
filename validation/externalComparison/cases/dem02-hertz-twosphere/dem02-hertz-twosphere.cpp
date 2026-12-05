/// @file dem02-hertz-twosphere.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem02-hertz-twosphere fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/f9720ce2d176d615495d1d6c31349b1f71be1c73/unittest/granular/tests/dem02-hertz-twosphere-3d-si.yaml
    CaseSettings configureDem02HertzTwosphere(ComparisonSolver& solver)
    {
        const CaseSettings settings{"dem02-hertz-twosphere", "LAMMPS", "PASS", 2e-08, 2508, {0.0, 0.0, 0.0}, {}};

        const int sphereMaterial = solver.addParticleMaterial(49999950000.0, 0.0, 1.0, 2800.0);

        solver.addSphere("left",
                         {-0.0101, 0.0, 0.0},
                         {10.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         sphereMaterial,
                         0.01);
        solver.addSphere("right",
                         {0.0101, 0.0, 0.0},
                         {-10.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         sphereMaterial,
                         0.01);

        solver.setContactPair(
            {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, sphereMaterial, sphereMaterial, false, false);

        solver.setDomain({-0.0306016, -0.02, -0.02}, {0.0306016, 0.02, 0.02});
        return settings;
    }
} // namespace fundem::validation::lammps
