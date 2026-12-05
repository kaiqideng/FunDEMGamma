/// @file dem01-hooke-twosphere-e02.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem01-hooke-twosphere-e02 fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem01-hooke-twosphere-e02-3d-si.yaml
    CaseSettings configureDem01HookeTwosphereE02(ComparisonSolver& solver)
    {
        const CaseSettings settings{"dem01-hooke-twosphere-e02",
                                    "LAMMPS",
                                    "PASS",
                                    2.9999999999999997e-08,
                                    2795,
                                    {0.0, 0.0, 0.0},
                                    {
                                        {2795, "momentum_x", "left", "absolute", 0.0, 1.4137166941154069e-05},
                                        {2795, "restitution", "left", "relative", 0.20000000000000001, 0.02},
                                    }};

        const int particleMaterial = solver.addParticleMaterial(10000.0, 0.25, 0.20000000000000001, 2700.0);

        solver.addSphere("left",
                         {-0.0025500000000000002, 0.0, 0.0},
                         {2.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.0025000000000000001);
        solver.addSphere("right",
                         {0.0025500000000000002, 0.0, 0.0},
                         {-2.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.0025000000000000001);

        solver.setContactPair({1000000.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0},
                              particleMaterial,
                              particleMaterial,
                              true,
                              false);

        solver.setDomain({-0.0077177000000000009, -0.0050000000000000001, -0.0050000000000000001},
                         {0.0077177000000000009, 0.0050000000000000001, 0.0050000000000000001});
        return settings;
    }
} // namespace fundem::validation::lammps
