/// @file dem10-freefall.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem10-freefall fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem10-freefall-3d-si.yaml
    CaseSettings configureDem10Freefall(ComparisonSolver& solver)
    {
        const CaseSettings settings{
            "dem10-freefall",
            "LAMMPS",
            "PASS",
            1.0000000000000001e-05,
            8000,
            {0.0, 0.0, -9.8100000000000005},
            {
                {8000, "z", "sphere", "relative", 0.018607999999998681, 1.0000000000000001e-09},
                {8000, "vz", "sphere", "relative", -0.78480000000001648, 1.0000000000000001e-09},
            }};

        const int particleMaterial = solver.addParticleMaterial(10000.0, 0.25, 1.0, 2700.0);

        solver.addSphere("sphere",
                         {0.0, 0.0, 0.050000000000000003},
                         {0.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.0025000000000000001);

        solver.setContactPair({10000.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0},
                              particleMaterial,
                              particleMaterial,
                              true,
                              false);

        solver.setDomain({-0.0050000000000000001, -0.0050000000000000001, 0.013607999999999997},
                         {0.0050000000000000001, 0.0050000000000000001, 0.08639200000000001});
        return settings;
    }
} // namespace fundem::validation::lammps
