/// @file pfc-linear-restitution-md0-beta06.cpp
#include "PfcCaseSetup.h"

namespace fundem::validation
{
    CaseSettings configurePfcBeta06(ComparisonSolver& solver)
    {
        constexpr Real restitution = 0.094780224842154856;
        return preparePfcDropCase(
            solver, {1.15, 0.05, 0}, {{"sphere", {1.15, 0.05, 1}, restitution}},
            k_pfcBeta06Id, restitution, false);
    }
} // namespace fundem::validation
