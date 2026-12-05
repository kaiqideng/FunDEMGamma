/// @file dem01-hertz-twosphere.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem01-hertz-twosphere fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/f9720ce2d176d615495d1d6c31349b1f71be1c73/unittest/granular/tests/dem01-hertz-twosphere-3d-si.yaml
    CaseSettings configureDem01HertzTwosphere(ComparisonSolver& solver)
    {
        const CaseSettings settings{"dem01-hertz-twosphere", "LAMMPS", "PASS", 1e-08, 5100, {0.0, 0.0, 0.0}, {}};

        const int sphereMaterial = solver.addParticleMaterial(70000000000.0, 0.33000000000000002, 0.5, 2700.0);

        solver.addSphere("left",
                         {-0.0025500000000000002, 0.0, 0.0},
                         {2.0, 0.0, 0.0},
                         {0.0, 0.0, 22.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         sphereMaterial,
                         0.0025000000000000001);
        solver.addSphere("right",
                         {0.0025500000000000002, 0.0, 0.0},
                         {-2.0, 0.0, 0.0},
                         {0.0, 0.0, -22.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         sphereMaterial,
                         0.0025000000000000001);

        solver.setContactPair({0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.40000000000000002, 0.0, 0.0},
                              sphereMaterial,
                              sphereMaterial,
                              false,
                              false);

        solver.setDomain({-0.0076520000000000008, -0.0050000000000000001, -0.0050000000000000001},
                         {0.0076520000000000008, 0.0050000000000000001, 0.0050000000000000001});
        return settings;
    }
} // namespace fundem::validation::lammps
