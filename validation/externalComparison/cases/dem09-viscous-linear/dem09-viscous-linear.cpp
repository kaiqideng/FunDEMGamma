/// @file dem09-viscous-linear.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem09-viscous-linear fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem09-viscous-linear-3d-si.yaml
    CaseSettings configureDem09ViscousLinear(ComparisonSolver& solver)
    {
        const CaseSettings settings{
            "dem09-viscous-linear", "LAMMPS", "PASS", 0.0001, 800, {0.0, 0.0, -9.8100000000000005}, {}};

        const int sphereMaterial = solver.addParticleMaterial(10000.0, 0.33000000000000002, 1.0, 2000.0);

        solver.addSphere("sphere",
                         {0.0, 0.0, 0.0080000000000000002},
                         {0.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         sphereMaterial,
                         5.0000000000000002e-05);

        solver.setDragRate(95.4929658551372);
        solver.setDomain({-0.0001, -0.0001, -0.023492000000000006}, {0.0001, 0.0001, 0.039492000000000006});
        return settings;
    }
} // namespace fundem::validation::lammps
