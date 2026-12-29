/// @file PfcCaseSetup.h
#pragma once

#include "Comparison.h"

#include <string>
#include <vector>

namespace fundem::validation
{
    inline constexpr char k_pfcBeta02Id[] = "pfc-linear-restitution-md0-beta02";
    inline constexpr char k_pfcBeta06Id[] = "pfc-linear-restitution-md0-beta06";
    inline constexpr char k_pfcSweepId[] = "pfc-linear-restitution-md0-sweep";

    /// Specifies a sphere in the original PFC drop test.
    class PfcDropBall
    {
    public:
        std::string id_;
        Vec3 position_;
        Real restitution_{0};
    };

    /// Builds the common fixed plane and assigns the case's sphere and wall materials.
    CaseSettings preparePfcDropCase(
        ComparisonSolver& solver, const Vec3& wallPosition, const std::vector<PfcDropBall>& balls,
        const char* id, Real wallRestitution, bool usesAllMaterialPairs);

    /// Configures a single drop with a normal damping ratio of 0.2.
    CaseSettings configurePfcBeta02(ComparisonSolver& solver);
    /// Configures a single drop with a normal damping ratio of 0.6.
    CaseSettings configurePfcBeta06(ComparisonSolver& solver);
    /// Configures the sixteen-ball damping sweep.
    CaseSettings configurePfcSweep(ComparisonSolver& solver);
} // namespace fundem::validation
