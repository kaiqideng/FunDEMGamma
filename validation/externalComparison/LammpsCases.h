/// @file LammpsCases.h
#pragma once

#include "Comparison.h"

#include "geometry/types/GeometryInput.h"
#include "math/FixedArray.h"

#include <array>
#include <vector>

namespace fundem::validation::lammps
{
    /// Local node indices of one surface triangle.
    using TriangleIndices = std::array<int, 3>;

    /// Recreates the exact reference sampling grid and surface mesh of an axis-aligned plane.
    GeometryInput preparePlaneWall(const Vec3& normal,
                                   const Vec3& sdfGridOrigin,
                                   const FixedArray<int, 3>& sdfGridNodeCountsPerAxis,
                                   const std::vector<Vec3>& nodePositions,
                                   const std::vector<TriangleIndices>& faceIndices,
                                   Real sdfGridSpacing);

    /// Recreates the cylindrical cavity and the exact reference sampling grid.
    GeometryInput prepareCylinderWall(const Vec3& bottom,
                                      const Vec3& top,
                                      const Vec3& sdfGridOrigin,
                                      const FixedArray<int, 3>& sdfGridNodeCountsPerAxis,
                                      const std::vector<Vec3>& nodePositions,
                                      const std::vector<TriangleIndices>& faceIndices,
                                      Real radius,
                                      Real sdfGridSpacing);

    /// Each setup configures a LAMMPS comparison and returns its time step, loading and checks.
    CaseSettings configureDem01HertzTsuji(ComparisonSolver& solver);
    CaseSettings configureDem01HertzTwosphere(ComparisonSolver& solver);
    CaseSettings configureDem01Hooke2dLj(ComparisonSolver& solver);
    CaseSettings configureDem01HookeMassvel(ComparisonSolver& solver);
    CaseSettings configureDem01HookeTwosphere(ComparisonSolver& solver);
    CaseSettings configureDem01HookeTwosphereE02(ComparisonSolver& solver);
    CaseSettings configureDem01HookeTwosphereE08(ComparisonSolver& solver);
    CaseSettings configureDem01HookeVeldamp(ComparisonSolver& solver);
    CaseSettings configureDem01HookehistoryTwosphere(ComparisonSolver& solver);
    CaseSettings configureDem01LegacyHookeTwosphere(ComparisonSolver& solver);
    CaseSettings configureDem01LegacyHookehistoryTwosphere(ComparisonSolver& solver);
    CaseSettings configureDem02HertzPeak(ComparisonSolver& solver);
    CaseSettings configureDem02HertzTwosphere(ComparisonSolver& solver);
    CaseSettings configureDem02HertzmaterialTwosphere(ComparisonSolver& solver);
    CaseSettings configureDem02LegacyHertzhistoryTwosphere(ComparisonSolver& solver);
    CaseSettings configureDem03HertzPeakWall(ComparisonSolver& solver);
    CaseSettings configureDem03HertzTsujiWall(ComparisonSolver& solver);
    CaseSettings configureDem03HertzWall(ComparisonSolver& solver);
    CaseSettings configureDem03HertzmaterialWall(ComparisonSolver& solver);
    CaseSettings configureDem03LegacyHertzhistoryWall(ComparisonSolver& solver);
    CaseSettings configureDem04HertzOblique(ComparisonSolver& solver);
    CaseSettings configureDem04HookehistoryOblique(ComparisonSolver& solver);
    CaseSettings configureDem05HookehistorySlip(ComparisonSolver& solver);
    CaseSettings configureDem05MindlinSlip(ComparisonSolver& solver);
    CaseSettings configureDem05SlipMu02(ComparisonSolver& solver);
    CaseSettings configureDem05Sliptime(ComparisonSolver& solver);
    CaseSettings configureDem06HookehistorySpin(ComparisonSolver& solver);
    CaseSettings configureDem06SpinIdentical(ComparisonSolver& solver);
    CaseSettings configureDem07HookeRolling(ComparisonSolver& solver);
    CaseSettings configureDem09ViscousLinear(ComparisonSolver& solver);
    CaseSettings configureDem10Freefall(ComparisonSolver& solver);
    CaseSettings configureDem10Stack(ComparisonSolver& solver);
    CaseSettings configureDem11Regionwall(ComparisonSolver& solver);
    CaseSettings configureDem13TwistSds(ComparisonSolver& solver);
    CaseSettings configureDem15HookeOblique(ComparisonSolver& solver);
} // namespace fundem::validation::lammps
