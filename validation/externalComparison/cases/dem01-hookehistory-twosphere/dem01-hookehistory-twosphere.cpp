/// @file dem01-hookehistory-twosphere.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem01-hookehistory-twosphere fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/f9720ce2d176d615495d1d6c31349b1f71be1c73/unittest/granular/tests/dem01-hookehistory-twosphere-3d-si.yaml
    CaseSettings configureDem01HookehistoryTwosphere(ComparisonSolver& solver)
    {
        const CaseSettings settings{
            "dem01-hookehistory-twosphere", "LAMMPS", "PASS", 2.9999999999999997e-08, 2795, {0.0, 0.0, 0.0}, {}};

        const int sphereMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 0.5, 2700.0);

        solver.addSphere("left",
                         {-0.0025500000000000002, 0.0, 0.0},
                         {2.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         sphereMaterial,
                         0.0025000000000000001);
        solver.addSphere("right",
                         {0.0025500000000000002, 0.0, 0.0},
                         {-2.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         sphereMaterial,
                         0.0025000000000000001);

        solver.setContactPair({1000000.0, 280000.0, 0.0, 0.0},
                              {4.0504686871515867, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0},
                              sphereMaterial,
                              sphereMaterial,
                              true,
                              true);

        solver.setDomain({-0.0077177000000000009, -0.0050000000000000001, -0.0050000000000000001},
                         {0.0077177000000000009, 0.0050000000000000001, 0.0050000000000000001});
        return settings;
    }
} // namespace fundem::validation::lammps
