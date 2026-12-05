/// @file dem01-hertz-tsuji.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem01-hertz-tsuji fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem01-hertz-tsuji-3d-si.yaml
    CaseSettings configureDem01HertzTsuji(ComparisonSolver& solver)
    {
        const CaseSettings settings{"dem01-hertz-tsuji",
                                    "LAMMPS",
                                    "PASS",
                                    1e-08,
                                    5100,
                                    {0.0, 0.0, 0.0},
                                    {
                                        {4100, "momentum_x", "left", "absolute", 0.0, 1.4137166941154069e-05},
                                        {4100, "restitution", "left", "relative", 0.5, 0.02},
                                    }};

        const int particleMaterial =
            solver.addParticleMaterial(70000000000.0, 0.33000000000000002, 0.49991645217278552, 2700.0);

        solver.addSphere("left",
                         {-0.0025500000000000002, 0.0, 0.0},
                         {2.0, 0.0, 0.0},
                         {0.0, 0.0, 22.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.0025000000000000001);
        solver.addSphere("right",
                         {0.0025500000000000002, 0.0, 0.0},
                         {-2.0, 0.0, 0.0},
                         {0.0, 0.0, -22.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.0025000000000000001);

        solver.setContactPair({0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.40000000000000002, 0.0, 0.0},
                              particleMaterial,
                              particleMaterial,
                              false,
                              false);

        solver.setDomain({-0.0076520000000000008, -0.0050000000000000001, -0.0050000000000000001},
                         {0.0076520000000000008, 0.0050000000000000001, 0.0050000000000000001});
        return settings;
    }
} // namespace fundem::validation::lammps
