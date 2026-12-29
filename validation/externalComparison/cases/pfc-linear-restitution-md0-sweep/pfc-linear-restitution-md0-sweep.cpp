/// @file pfc-linear-restitution-md0-sweep.cpp
#include "PfcCaseSetup.h"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace fundem::validation
{
    CaseSettings configurePfcSweep(ComparisonSolver& solver)
    {
        // Published normal damping ratios in row order: 0, .01 to .05, .1 to 1.
        // Each sphere material is paired with a wall whose restitution coefficient is one.
        constexpr std::array<Real, 16> sphereRestitutions{
            1,
            0.9399976271057352,
            0.88517327192459394,
            0.83489372754441116,
            0.78862498034990658,
            0.74591352594170146,
            0.57387074184313736,
            0.35742362021006774,
            0.22874735907083726,
            0.14536170331729087,
            0.088751503041589533,
            0.049747659602316682,
            0.023535120638067897,
            0.0076402406044936916,
            0.00076245881078512495,
            0
        };
        std::vector<PfcDropBall> balls;
        balls.reserve(sphereRestitutions.size());
        for (std::size_t sphereIndex = 0; sphereIndex < sphereRestitutions.size(); ++sphereIndex)
        {
            const Real centerX = 0.05 + 0.1 * sphereIndex;
            const std::string sphereName =
                "ball-" + std::string(sphereIndex < 9 ? "0" : "") + std::to_string(sphereIndex + 1);
            balls.push_back({sphereName, {centerX, 0.05, 1}, sphereRestitutions[sphereIndex]});
        }
        return preparePfcDropCase(solver, {0.8, 0.1, 0}, balls, k_pfcSweepId, 1, true);
    }
} // namespace fundem::validation
