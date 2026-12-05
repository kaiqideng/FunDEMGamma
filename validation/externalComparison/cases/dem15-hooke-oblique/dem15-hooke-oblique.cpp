/// @file dem15-hooke-oblique.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem15-hooke-oblique fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem15-hooke-oblique-3d-si.yaml
    CaseSettings configureDem15HookeOblique(ComparisonSolver& solver)
    {
        const CaseSettings settings{"dem15-hooke-oblique",
                                    "LAMMPS",
                                    "PASS",
                                    1e-08,
                                    7000,
                                    {0.0, 0.0, 0.0},
                                    {
                                        {7000, "vx", "left", "relative", -0.69999999999999996, 0.01},
                                        {7000, "vy", "left", "relative", 1.575, 0.01},
                                        {7000, "wz", "left", "relative", -425.0, 0.01},
                                        {7000, "vx", "right", "relative", 0.69999999999999996, 0.01},
                                        {7000, "vy", "right", "relative", -1.575, 0.01},
                                        {7000, "wz", "right", "relative", -425.0, 0.01},
                                    }};

        const int particleMaterial = solver.addParticleMaterial(10000.0, 0.25, 0.69999999999999996, 2700.0);

        solver.addSphere("left",
                         {-0.0025500000000000002, -0.0001, 0.0},
                         {1.0, 2.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.0025000000000000001);
        solver.addSphere("right",
                         {0.0025500000000000002, 0.0001, 0.0},
                         {-1.0, -2.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.0025000000000000001);

        solver.setContactPair({300000000.0, 80000000.0, 0.0, 0.0},
                              {36.732751400992463, 0.0, 0.0, 0.0},
                              {0.25, 0.0, 0.0},
                              particleMaterial,
                              particleMaterial,
                              true,
                              true);

        solver.setDomain({-0.00762, -0.0052399999999999999, -0.0050000000000000001},
                         {0.00762, 0.0052399999999999999, 0.0050000000000000001});
        return settings;
    }
} // namespace fundem::validation::lammps
