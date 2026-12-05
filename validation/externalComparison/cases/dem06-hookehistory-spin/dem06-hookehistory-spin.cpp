/// @file dem06-hookehistory-spin.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem06-hookehistory-spin fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/f9720ce2d176d615495d1d6c31349b1f71be1c73/unittest/granular/tests/dem06-hookehistory-spin-3d-si.yaml
    CaseSettings configureDem06HookehistorySpin(ComparisonSolver& solver)
    {
        const CaseSettings settings{
            "dem06-hookehistory-spin", "LAMMPS", "PASS", 9.9999999999999995e-07, 1800, {0.0, 0.0, 0.0}, {}};

        const int smallMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 0.5, 2700.0);
        const int largeMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 0.5, 2700000.0);

        solver.addSphere("small",
                         {0.0, 0.0, 0.60001000000000004},
                         {0.0, 0.0, -0.20000000000000001},
                         {0.0, 22.859999999999999, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         smallMaterial,
                         0.10000000000000001);
        solver.addSphere("large",
                         {0.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         largeMaterial,
                         0.5);

        solver.setContactPair({120000000.0, 34000000.0, 0.0, 0.0},
                              {15874.466906486981, 0.0, 0.0, 0.0},
                              {0.40000000000000002, 0.0, 0.0},
                              smallMaterial,
                              largeMaterial,
                              true,
                              true);

        solver.setDomain({-1.0, -1.0, -1.0}, {1.0, 1.0, 1.2003699999999999});
        return settings;
    }
} // namespace fundem::validation::lammps
