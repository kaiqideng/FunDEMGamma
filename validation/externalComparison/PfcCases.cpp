/// @file PfcCases.cpp
#include "PfcCaseSetup.h"

#include "geometry/types/myLevelsetGeometry.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fundem::validation
{
    namespace
    {
        constexpr Real k_timeStep = 1.e-5;
        constexpr int k_steps = 100000;
        constexpr Vec3 k_gravity{0, 0, -10};
        constexpr Real k_radius = 0.025;
        constexpr Real k_density = 2650;
        constexpr Real k_youngModulus = 10000;
        constexpr Real k_poissonRatio = 0.33;
        constexpr Real k_wallSideLength = 2;
        constexpr Real k_wallBoundingRadius = 1.4142135623730951;
        constexpr Real k_wallSdfGridSpacing = 0.03125;
        constexpr std::array<Real, 4> k_contactStiffness{50000, 0, 0, 0};
        constexpr std::array<Real, 4> k_contactDashpots{};
        constexpr std::array<Real, 3> k_contactFriction{};
    } // namespace

    CaseSettings preparePfcDropCase(
        ComparisonSolver& solver, const Vec3& wallPosition, const std::vector<PfcDropBall>& balls,
        const char* id, Real wallRestitution, bool usesAllMaterialPairs)
    {
        const int wallMaterial = solver.addParticleMaterial(
            k_youngModulus, k_poissonRatio, wallRestitution, k_density);
        levelset::PlaneWall plane(Vec3::unitZ(), k_wallSideLength);
        // The first positive distance on a lateral grid face must exceed the drop-ball radius.
        plane.buildLevelsetGrid(k_wallSdfGridSpacing, 2);
        solver.addWall("wall", plane, wallPosition, {}, {}, {}, wallMaterial);

        constexpr Real duration = k_timeStep * k_steps;
        constexpr Real gravityTravel = 0.5 * -k_gravity.z * duration * duration;
        const Vec3 wallMargin{k_wallBoundingRadius, k_wallBoundingRadius, k_wallBoundingRadius + gravityTravel};
        const Vec3 sphereMargin{k_radius, k_radius, k_radius + gravityTravel};
        Vec3 lowerBound = wallPosition - wallMargin;
        Vec3 upperBound = wallPosition + wallMargin;

        std::vector<int> materialIndices{wallMaterial};
        for (const PfcDropBall& ball : balls)
        {
            const int sphereMaterial = solver.addParticleMaterial(
                k_youngModulus, k_poissonRatio, ball.restitution_, k_density);
            materialIndices.push_back(sphereMaterial);
            solver.addSphere(ball.id_, ball.position_, {}, {}, {}, sphereMaterial, k_radius);

            for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
            {
                lowerBound[axis] = std::min(lowerBound[axis], ball.position_[axis] - sphereMargin[axis]);
                upperBound[axis] = std::max(upperBound[axis], ball.position_[axis] + sphereMargin[axis]);
            }
        }

        if (usesAllMaterialPairs)
        {
            // Beta configured all 153 unordered sweep pairs, including self-pairs.
            for (std::size_t first = 0; first < materialIndices.size(); ++first)
            {
                for (std::size_t second = first; second < materialIndices.size(); ++second)
                {
                    solver.setContactPair(k_contactStiffness, k_contactDashpots, k_contactFriction,
                                          materialIndices[first], materialIndices[second], true, false);
                }
            }
        }
        else
        {
            solver.setContactPair(k_contactStiffness, k_contactDashpots, k_contactFriction,
                                  materialIndices[1], wallMaterial, true, false);
        }
        solver.setDomain(lowerBound - Vec3{k_wallBoundingRadius}, upperBound + Vec3{k_wallBoundingRadius});

        // Historical Beta outcome is provenance. Derive the live first-apex checks from the trajectory.
        return {id, "PFC", "PASS", k_timeStep, k_steps, k_gravity, {}};
    }

    CaseSettings configurePfcCase(ComparisonSolver& solver, std::string_view caseId)
    {
        if (caseId == k_pfcBeta02Id)
        {
            return configurePfcBeta02(solver);
        }
        if (caseId == k_pfcBeta06Id)
        {
            return configurePfcBeta06(solver);
        }
        if (caseId == k_pfcSweepId)
        {
            return configurePfcSweep(solver);
        }
        throw std::invalid_argument("Unknown PFC validation case: " + std::string(caseId));
    }
} // namespace fundem::validation
