/// @file LammpsCases.cpp
#include "LammpsCases.h"

#include "geometry/types/SurfaceNode.h"
#include "geometry/types/SurfaceTriangle.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace fundem::validation::lammps
{
    namespace
    {
        /// Samples the wall distance field and divides the mesh area equally among its surface nodes.
        /// @tparam t_distance Evaluates the signed distance at a local grid node.
        template <class t_distance>
        GeometryInput prepareWall(const Vec3& sdfGridOrigin,
                                  const FixedArray<int, 3>& sdfGridNodeCountsPerAxis,
                                  const std::vector<Vec3>& nodePositions,
                                  const std::vector<TriangleIndices>& faceIndices,
                                  const t_distance& signedDistance,
                                  Real sdfGridSpacing)
        {
            GeometryInput geometry;
            geometry.setGrid(sdfGridOrigin, sdfGridNodeCountsPerAxis, sdfGridSpacing);
            const auto nodeCount = static_cast<std::size_t>(sdfGridNodeCountsPerAxis[0]) * sdfGridNodeCountsPerAxis[1] *
                                   sdfGridNodeCountsPerAxis[2];
            std::vector<Real> distances;
            distances.reserve(nodeCount);
            for (int z = 0; z < sdfGridNodeCountsPerAxis[2]; ++z)
            {
                for (int y = 0; y < sdfGridNodeCountsPerAxis[1]; ++y)
                {
                    for (int x = 0; x < sdfGridNodeCountsPerAxis[0]; ++x)
                    {
                        const Vec3 position = sdfGridOrigin + Vec3{Real(x), Real(y), Real(z)} * sdfGridSpacing;
                        distances.push_back(signedDistance(position));
                    }
                }
            }

            Real surfaceArea = 0;
            std::vector<SurfaceTriangle> triangles;
            triangles.reserve(faceIndices.size());
            for (const auto& face : faceIndices)
            {
                const Vec3& first = nodePositions[face[0]];
                const Vec3& second = nodePositions[face[1]];
                const Vec3& third = nodePositions[face[2]];
                surfaceArea += 0.5 * norm(cross(second - first, third - first));
                triangles.emplace_back().setNodeIndices({face[0], face[1], face[2]});
            }
            // Every reference surface has nodes and positive triangle area.
            const Real nodeArea = surfaceArea / static_cast<Real>(nodePositions.size());
            std::vector<SurfaceNode> nodes(nodePositions.size());
            for (std::size_t nodeIndex = 0; nodeIndex < nodes.size(); ++nodeIndex)
            {
                nodes[nodeIndex].setLocalPosition(nodePositions[nodeIndex]);
                nodes[nodeIndex].setArea(nodeArea);
            }
            geometry.setSignedDistances(std::move(distances));
            geometry.setSurfaceNodes(std::move(nodes));
            geometry.setSurfaceTriangles(std::move(triangles));
            return geometry;
        }
    } // namespace

    /// Builds a plane through the local origin using the supplied normal and surface mesh.
    GeometryInput preparePlaneWall(const Vec3& normal,
                                   const Vec3& sdfGridOrigin,
                                   const FixedArray<int, 3>& sdfGridNodeCountsPerAxis,
                                   const std::vector<Vec3>& nodePositions,
                                   const std::vector<TriangleIndices>& faceIndices,
                                   Real sdfGridSpacing)
    {
        return prepareWall(
            sdfGridOrigin,
            sdfGridNodeCountsPerAxis,
            nodePositions,
            faceIndices,
            [&normal](const Vec3& position)
            {
                return dot(position, normal);
            },
            sdfGridSpacing);
    }

    /// Samples the signed distance to a cylindrical wall with positive distances inside the cavity.
    GeometryInput prepareCylinderWall(const Vec3& bottom,
                                      const Vec3& top,
                                      const Vec3& sdfGridOrigin,
                                      const FixedArray<int, 3>& sdfGridNodeCountsPerAxis,
                                      const std::vector<Vec3>& nodePositions,
                                      const std::vector<TriangleIndices>& faceIndices,
                                      Real radius,
                                      Real sdfGridSpacing)
    {
        const Vec3 axis = top - bottom;
        const Real axisSquared = dot(axis, axis);
        return prepareWall(
            sdfGridOrigin,
            sdfGridNodeCountsPerAxis,
            nodePositions,
            faceIndices,
            [&](const Vec3& position)
            {
                const Vec3 relative = position - bottom;
                const Real projection = dot(relative, axis);
                const Vec3 radialTerm = relative * axisSquared - axis * projection;
                const Real radialDistance = norm(radialTerm) - radius * axisSquared;
                const Real axialDistance = std::abs(projection - 0.5 * axisSquared) - 0.5 * axisSquared;
                const Real radialSquared = radialDistance * radialDistance;
                const Real axialSquared = axialDistance * axialDistance * axisSquared;
                const Real outsideRadial = std::max(radialDistance, Real{0});
                const Real outsideAxial = std::max(axialDistance, Real{0});
                const Real signedDistanceSquared =
                    std::max(radialDistance, axialDistance) < 0
                        ? -std::min(radialSquared, axialSquared)
                        : outsideRadial * outsideRadial + outsideAxial * outsideAxial * axisSquared;
                // The fixed reference cylinder has distinct finite rim centers.
                return -std::copysign(std::sqrt(std::abs(signedDistanceSquared)) / axisSquared, signedDistanceSquared);
            },
            sdfGridSpacing);
    }
} // namespace fundem::validation::lammps

namespace fundem::validation
{
    CaseSettings configureLammpsCase(ComparisonSolver& solver, std::string_view caseId)
    {
        using ConfigureCase = CaseSettings (*)(ComparisonSolver&);
        constexpr std::pair<std::string_view, ConfigureCase> k_cases[]{
            {"dem01-hertz-tsuji", lammps::configureDem01HertzTsuji},
            {"dem01-hertz-twosphere", lammps::configureDem01HertzTwosphere},
            {"dem01-hooke-2d-lj", lammps::configureDem01Hooke2dLj},
            {"dem01-hooke-massvel", lammps::configureDem01HookeMassvel},
            {"dem01-hooke-twosphere", lammps::configureDem01HookeTwosphere},
            {"dem01-hooke-twosphere-e02", lammps::configureDem01HookeTwosphereE02},
            {"dem01-hooke-twosphere-e08", lammps::configureDem01HookeTwosphereE08},
            {"dem01-hooke-veldamp", lammps::configureDem01HookeVeldamp},
            {"dem01-hookehistory-twosphere", lammps::configureDem01HookehistoryTwosphere},
            {"dem01-legacy-hooke-twosphere", lammps::configureDem01LegacyHookeTwosphere},
            {"dem01-legacy-hookehistory-twosphere", lammps::configureDem01LegacyHookehistoryTwosphere},
            {"dem02-hertz-peak", lammps::configureDem02HertzPeak},
            {"dem02-hertz-twosphere", lammps::configureDem02HertzTwosphere},
            {"dem02-hertzmaterial-twosphere", lammps::configureDem02HertzmaterialTwosphere},
            {"dem02-legacy-hertzhistory-twosphere", lammps::configureDem02LegacyHertzhistoryTwosphere},
            {"dem03-hertz-peak-wall", lammps::configureDem03HertzPeakWall},
            {"dem03-hertz-tsuji-wall", lammps::configureDem03HertzTsujiWall},
            {"dem03-hertz-wall", lammps::configureDem03HertzWall},
            {"dem03-hertzmaterial-wall", lammps::configureDem03HertzmaterialWall},
            {"dem03-legacy-hertzhistory-wall", lammps::configureDem03LegacyHertzhistoryWall},
            {"dem04-hertz-oblique", lammps::configureDem04HertzOblique},
            {"dem04-hookehistory-oblique", lammps::configureDem04HookehistoryOblique},
            {"dem05-hookehistory-slip", lammps::configureDem05HookehistorySlip},
            {"dem05-mindlin-slip", lammps::configureDem05MindlinSlip},
            {"dem05-slip-mu02", lammps::configureDem05SlipMu02},
            {"dem05-sliptime", lammps::configureDem05Sliptime},
            {"dem06-hookehistory-spin", lammps::configureDem06HookehistorySpin},
            {"dem06-spin-identical", lammps::configureDem06SpinIdentical},
            {"dem07-hooke-rolling", lammps::configureDem07HookeRolling},
            {"dem09-viscous-linear", lammps::configureDem09ViscousLinear},
            {"dem10-freefall", lammps::configureDem10Freefall},
            {"dem10-stack", lammps::configureDem10Stack},
            {"dem11-regionwall", lammps::configureDem11Regionwall},
            {"dem13-twist-sds", lammps::configureDem13TwistSds},
            {"dem15-hooke-oblique", lammps::configureDem15HookeOblique},
        };
        for (const auto& [id, configure] : k_cases)
        {
            if (id == caseId)
            {
                return configure(solver);
            }
        }
        throw std::invalid_argument("Unknown LAMMPS validation case: " + std::string(caseId));
    }
} // namespace fundem::validation
