/// @file pfc-linear-restitution-md0-beta02.cpp
#include "PfcCaseSetup.h"

namespace fundem::validation
{
    CaseSettings configurePfcBeta02(ComparisonSolver& solver)
    {
        constexpr Real restitution = 0.52662059933030303;
        return preparePfcDropCase(
            solver, {0.8, 0.1, 0}, {{"sphere", {0.75, 0.05, 1}, restitution}},
            k_pfcBeta02Id, restitution, false);
    }
} // namespace fundem::validation
