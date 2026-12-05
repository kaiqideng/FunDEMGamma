/// @file dem02-hertz-peak.cpp
#include "../../LammpsCases.h"

namespace fundem::validation::lammps
{
    /// Reproduces the Beta dem02-hertz-peak fixture from its pinned LAMMPS reference.
    // https://github.com/lammps/lammps/blob/29dd3fd7642a6fe9e8b4dd99120df4068b221250/unittest/granular/tests/dem02-hertz-peak-3d-si.yaml
    CaseSettings configureDem02HertzPeak(ComparisonSolver& solver)
    {
        const CaseSettings settings{"dem02-hertz-peak",
                                    "LAMMPS",
                                    "PASS",
                                    2e-08,
                                    2508,
                                    {0.0, 0.0, 0.0},
                                    {
                                        {1508, "overlap", "left", "relative", 0.00027411268366588467, 0.01},
                                        {1508, "normal_force", "left", "relative", 10696.88970293861, 0.01},
                                    }};

        const int particleMaterial = solver.addParticleMaterial(46874953125.0, 0.25, 1.0, 2800.0);

        solver.addSphere("left",
                         {-0.0101, 0.0, 0.0},
                         {10.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.01);
        solver.addSphere("right",
                         {0.0101, 0.0, 0.0},
                         {-10.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0},
                         Quaternion{1.0, 0.0, 0.0, 0.0},
                         particleMaterial,
                         0.01);

        solver.setContactPair({0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0, 0.0},
                              {0.0, 0.0, 0.0},
                              particleMaterial,
                              particleMaterial,
                              false,
                              false);

        solver.setDomain({-0.0306016, -0.02, -0.02}, {0.0306016, 0.02, 0.02});
        return settings;
    }
} // namespace fundem::validation::lammps
