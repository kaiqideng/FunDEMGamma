/// @file dem06-spin-identical.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem06-spin-identical fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem06-spin-identical-3d-si.yaml
    CaseSettings configureDem06SpinIdentical(ComparisonSolver& solver)
    {
        const CaseSettings settings{"dem06-spin-identical",
                                    "LAMMPS",
                                    "PASS",
                                    9.9999999999999995e-08,
                                    2400,
                                    {0.0, 0.0, 0.0},
                                    {
                                        {2400, "wy", "lower", "relative", 22.859999999999999, 1e-08},
                                        {2400, "vx", "lower", "absolute", 0.0, 1e-08},
                                        {2400, "vy", "lower", "absolute", 0.0, 1e-08},
                                    }};

        const int particleMaterial = solver.addParticleMaterial(70000000000.0, 0.33000000000000002, 0.5, 2700.0);

        solver.addSphere("lower",
                         {0.0, 0.0, -0.0025249999999999999},
                         {0.0, 0.0, 0.20000000000000001},
                         {0.0, 22.859999999999999, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.0025000000000000001);
        solver.addSphere("upper",
                         {0.0, 0.0, 0.0025249999999999999},
                         {0.0, 0.0, -0.20000000000000001},
                         {0.0, -22.859999999999999, 0.0},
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

        solver.setDomain({-0.0050000000000000001, -0.0050000000000000001, -0.0075729999999999999},
                         {0.0050000000000000001, 0.0050000000000000001, 0.0075729999999999999});
        return settings;
    }
} // namespace fundem::validation::lammps
