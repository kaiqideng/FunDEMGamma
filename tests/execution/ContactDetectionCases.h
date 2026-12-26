/// @file ContactDetectionCases.h
#pragma once

#include "execution/sharedCore/contactDetection.h"
#include "execution/sharedCore/levelSetParticleVerlet.h"
#include "geometry/storage/GeometryStorage.h"

#include "math/FixedArray.h"

#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

namespace fundem::test
{
    inline constexpr Real k_distanceEpsilon = std::numeric_limits<Real>::epsilon();

    FUNDEM_MATH_HD inline int checkSphereDetection()
    {
        if (!isNearlyEqual(computeEffectiveMass(0.25, 0.5), 4.0 / 3.0) ||
            computeEffectiveMass(0, 0.5) != 2 || computeEffectiveMass(0, 0) != 0 ||
            computeLevelSetNodeEffectiveMass(12, 2, 8) != 3 ||
            computeLevelSetNodeEffectiveMass(12, 0, 0) != 0)
        {
            return __LINE__;
        }

        Vec3 point, normal;
        Real overlap, effectiveRadius;
        const Vec3 master{3, 1, -2};
        const Vec3 slave{1, 1, -2};
        if (!detectSphereSphereContact(point, normal, overlap, effectiveRadius, master, slave, 1.5, 1) ||
            point != Vec3{1.75, 1, -2} || normal != Vec3::unitX() || overlap != 0.5 ||
            !isNearlyEqual(effectiveRadius, 0.6))
        {
            return __LINE__;
        }
        if (!detectSphereSphereContact(point, normal, overlap, effectiveRadius, slave, master, 1, 1.5) ||
            point != Vec3{1.75, 1, -2} || normal != -Vec3::unitX() || overlap != 0.5)
        {
            return __LINE__;
        }
        if (!hasBoundingSphereOverlap(master, slave, 1, 1) ||
            !detectSphereSphereContact(point, normal, overlap, effectiveRadius, master, slave, 1, 1) ||
            point != Vec3{2, 1, -2} || overlap != 0)
        {
            return __LINE__;
        }
        // A one-ulp penetration survives the narrow phase. A one-ulp gap survives only the candidate search.
        const Vec3 penetrating{::nextafter(2.0, 0.0), 0, 0};
        const Vec3 separated{::nextafter(2.0, 3.0), 0, 0};
        if (!detectSphereSphereContact(point, normal, overlap, effectiveRadius, {}, penetrating, 1, 1) ||
            overlap != 2 - penetrating.x ||
            !hasBoundingSphereOverlap({}, separated, 1, 1) ||
            detectSphereSphereContact(point, normal, overlap, effectiveRadius, {}, separated, 1, 1))
        {
            return __LINE__;
        }
        // The 2:3:6 direction is tangent in exact arithmetic, but the squared distance rounds above (2r)^2.
        constexpr Real k_scale = 0x1.f7d6ee5e2d6p-4;
        constexpr Real k_step = 0x1p-42;
        const Vec3 oblique{2 * k_scale, 3 * k_scale, 6 * k_scale};
        const Real radius = 3.5 * k_scale;
        if (!hasBoundingSphereOverlap({}, oblique, radius, radius) ||
            detectSphereSphereContact(point, normal, overlap, effectiveRadius, {}, oblique, radius, radius) ||
            detectSphereSphereContact(point, normal, overlap, effectiveRadius, {}, oblique, radius, radius - k_step) ||
            !detectSphereSphereContact(point, normal, overlap, effectiveRadius, {}, oblique, radius, radius + k_step) ||
            detail::abs(overlap - k_step) > k_distanceEpsilon)
        {
            return __LINE__;
        }
        // Squaring the rounded radius sqrt(3) yields a value just below the corner's squared distance.
        const Vec3 corner{1, 1, 1};
        if (!hasBoundingSphereOverlap(corner, Vec3::zero(), 0, norm(corner)))
        {
            return __LINE__;
        }
        if (hasBoundingSphereOverlap(master, slave, 0.5, 1) ||
            detectSphereSphereContact(point, normal, overlap, effectiveRadius, master, slave, 0.5, 1) ||
            point != Vec3::zero() || normal != Vec3::zero() || overlap != 0 || effectiveRadius != 0)
        {
            return __LINE__;
        }
        if (detectSphereSphereContact(point, normal, overlap, effectiveRadius, master, master, 1, 1))
        {
            return __LINE__;
        }
        return 0;
    }

    // Signed distance to a slab: phi(x) = |x - h| - h/2. The two cells have opposite normals.
    FUNDEM_MATH_HD inline int checkPhysicalSdfGridFaces()
    {
        const FixedArray<int, 3> sdfGridNodeCountsPerAxis{3, 2, 2};
        const Real sdfGridSpacings[]{0.013, 0.055, 3, 5};
        for (Real sdfGridSpacing : sdfGridSpacings)
        {
            const Real inverseSdfGridSpacing = 1 / sdfGridSpacing; // Both test spacings are positive.
            const Real upperFace = 2 * sdfGridSpacing;
            const Real positions[]{::nextafter(sdfGridSpacing, 0.0),
                                   sdfGridSpacing,
                                   ::nextafter(sdfGridSpacing, upperFace),
                                   ::nextafter(upperFace, sdfGridSpacing),
                                   upperFace,
                                   ::nextafter(upperFace, 2 * upperFace)};
            for (int query = 0; query < 6; ++query)
            {
                const Vec3 center{positions[query], 0, 0};
                int sdfCornerNodeIndices[8];
                Vec3 nearestSdfGridNodeOffset;
                const bool found = findSdfInterpolationCell(sdfCornerNodeIndices,
                                                            nearestSdfGridNodeOffset,
                                                            center,
                                                            {},
                                                            sdfGridNodeCountsPerAxis,
                                                            sdfGridSpacing,
                                                            inverseSdfGridSpacing);
                if (found != (query < 4))
                {
                    return __LINE__;
                }
                if (!found)
                {
                    continue;
                }
                const Real nearestFace = query == 3 ? upperFace : sdfGridSpacing;
                if (sdfCornerNodeIndices[0] != (query == 0 ? 0 : 1) ||
                    nearestSdfGridNodeOffset.x != (center.x - nearestFace) * inverseSdfGridSpacing)
                {
                    return __LINE__;
                }
                Real sdfCornerSignedDistances[8];
                for (int sdfCornerIndex = 0; sdfCornerIndex < 8; ++sdfCornerIndex)
                {
                    const int x = sdfCornerNodeIndices[sdfCornerIndex] % sdfGridNodeCountsPerAxis[0];
                    sdfCornerSignedDistances[sdfCornerIndex] = (x == 1 ? -0.5 : 0.5) * sdfGridSpacing;
                }
                Vec3 point, normal;
                Real overlap;
                const Real expectedOverlap = 1.5 * sdfGridSpacing - detail::abs(center.x - sdfGridSpacing);
                if (!detectSphereLevelSetContact(point,
                                                 normal,
                                                 overlap,
                                                 center,
                                                 Quaternion::identity(),
                                                 nearestSdfGridNodeOffset,
                                                 sdfCornerSignedDistances,
                                                 inverseSdfGridSpacing,
                                                 sdfGridSpacing) ||
                    normal != (query == 0 ? -Vec3::unitX() : Vec3::unitX()) || !isNearlyEqual(overlap, expectedOverlap))
                {
                    return __LINE__;
                }
            }
        }
        // With origin = -h the third face is exactly 2*h. Rounding 3*h first moves it one double to the right.
        constexpr Real k_sdfGridSpacing = 0.1;
        const Vec3 sdfGridOrigin{-k_sdfGridSpacing, 0, 0};
        const Vec3 face{2 * k_sdfGridSpacing, 0, 0};
        const FixedArray<int, 3> internalFaceSdfNodeCounts{5, 2, 2};
        const FixedArray<int, 3> upperFaceSdfNodeCounts{4, 2, 2};
        int sdfCornerNodeIndices[8];
        Vec3 nearestSdfGridNodeOffset;
        if (!findSdfInterpolationCell(sdfCornerNodeIndices,
                                      nearestSdfGridNodeOffset,
                                      face,
                                      sdfGridOrigin,
                                      internalFaceSdfNodeCounts,
                                      k_sdfGridSpacing,
                                      10) ||
            sdfCornerNodeIndices[0] != 3 || nearestSdfGridNodeOffset.x != 0 ||
            findSdfInterpolationCell(sdfCornerNodeIndices,
                                     nearestSdfGridNodeOffset,
                                     face,
                                     sdfGridOrigin,
                                     upperFaceSdfNodeCounts,
                                     k_sdfGridSpacing,
                                     10))
        {
            return __LINE__;
        }
        return 0;
    }

    /// Checks buffered queries at a rotated finite grid face and a sign-equivalent reference quaternion.
    FUNDEM_MATH_HD inline int checkBufferedSdfCellBounds()
    {
        const Vec3 slavePosition{1.e6, -1.e6, 1.e6};
        const Quaternion slaveOrientation{0.5, 0.5, 0.5, 0.5};
        const FixedArray<int, 3> sdfGridNodeCountsPerAxis{3, 3, 3};
        const Vec3 outsideNode = slavePosition + rotateUnit(slaveOrientation, {2.03125, 0.5, 0.5});
        FixedArray<int, 3> minimumSdfCellCoordinates{}, maximumSdfCellCoordinates{};
        if (!computeBufferedSdfCellBounds(minimumSdfCellCoordinates,
                                          maximumSdfCellCoordinates,
                                          outsideNode,
                                          slavePosition,
                                          slaveOrientation,
                                          {},
                                          sdfGridNodeCountsPerAxis,
                                          1,
                                          1,
                                          0.0625) ||
            minimumSdfCellCoordinates[0] != 1 || maximumSdfCellCoordinates[0] != 1 ||
            computeBufferedSdfCellBounds(minimumSdfCellCoordinates,
                                         maximumSdfCellCoordinates,
                                         outsideNode,
                                         slavePosition,
                                         slaveOrientation,
                                         {},
                                         sdfGridNodeCountsPerAxis,
                                         1,
                                         1,
                                         0.015625))
        {
            return __LINE__;
        }

        // Only cell (1, 0, 0) is reachable with the larger buffer. A flag in its neighbor must not count.
        unsigned char sdfCellContactFlags[27]{};
        sdfCellContactFlags[1] = 1;
        if (!hasPotentialContactInSdfCells(
                outsideNode, slavePosition, slaveOrientation, {}, sdfGridNodeCountsPerAxis,
                1, 1, 0.0625, sdfCellContactFlags) ||
            hasPotentialContactInSdfCells(
                outsideNode, slavePosition, slaveOrientation, {}, sdfGridNodeCountsPerAxis,
                1, 1, 0.015625, sdfCellContactFlags))
        {
            return __LINE__;
        }
        sdfCellContactFlags[1] = 0;
        sdfCellContactFlags[0] = 1;
        if (hasPotentialContactInSdfCells(
                outsideNode, slavePosition, slaveOrientation, {}, sdfGridNodeCountsPerAxis,
                1, 1, 0.0625, sdfCellContactFlags))
        {
            return __LINE__;
        }

        // Even a tiny tilt of the envelope axis contributes its full chord to the motion bound.
        const Quaternion tilted{1, 0, 0, k_distanceEpsilon};
        if (computeLevelSetParticleVerletEnvelopeDisplacement(
                {}, {}, tilted, Quaternion::identity(), LevelSetVerletEnvelopeAxis::X, 2) != 4 * k_distanceEpsilon)
        {
            return __LINE__;
        }

        const Real touchingSdfCornerDistances[8]{0, 1, 1, 1, 1, 1, 1, 1};
        const Real separatedSdfCornerDistances[8]{0.25, 1, 1, 1, 1, 1, 1, 1};
        if (!canSdfCellContainContact(touchingSdfCornerDistances) ||
            canSdfCellContainContact(separatedSdfCornerDistances) ||
            computeLevelSetParticleVerletPointDisplacement(
                slavePosition, slavePosition, slaveOrientation, -slaveOrientation, 1) != 0)
        {
            return __LINE__;
        }
        return 0;
    }

    FUNDEM_MATH_HD inline int checkSdfCellBoundaries()
    {
        const FixedArray<int, 3> sdfGridNodeCountsPerAxis{3, 2, 2};
        const Vec3 sdfGridOrigin{2, -3, 5};
        int sdfCornerNodeIndices[8]{};
        Vec3 nearestSdfGridNodeOffset;
        if (!findSdfInterpolationCell(sdfCornerNodeIndices,
                                      nearestSdfGridNodeOffset,
                                      sdfGridOrigin,
                                      sdfGridOrigin,
                                      sdfGridNodeCountsPerAxis,
                                      0.5,
                                      2) ||
            nearestSdfGridNodeOffset != Vec3::zero())
        {
            return __LINE__;
        }
        const int expected[8]{0, 1, 3, 4, 6, 7, 9, 10};
        const Vec3 savedSdfNodeOffset{0.25, 0.5, -0.25};
        nearestSdfGridNodeOffset = savedSdfNodeOffset;
        for (int axis = 0; axis < 3; ++axis)
        {
            for (int side = 0; side < 2; ++side)
            {
                Vec3 outside = sdfGridOrigin;
                outside[axis] += side == 0 ? -0.125 : 0.5 * (sdfGridNodeCountsPerAxis[axis] - 1);
                if (findSdfInterpolationCell(sdfCornerNodeIndices,
                                             nearestSdfGridNodeOffset,
                                             outside,
                                             sdfGridOrigin,
                                             sdfGridNodeCountsPerAxis,
                                             0.5,
                                             2) ||
                    nearestSdfGridNodeOffset != savedSdfNodeOffset)
                {
                    return __LINE__;
                }
                for (int sdfCornerIndex = 0; sdfCornerIndex < 8; ++sdfCornerIndex)
                {
                    if (sdfCornerNodeIndices[sdfCornerIndex] != expected[sdfCornerIndex])
                    {
                        return __LINE__;
                    }
                }
            }
        }
        const FixedArray<int, 3> longSdfGridNodeCounts{258, 2, 2};
        const Vec3 distantSdfGridOrigin{-256, 0, 0};
        // At the upper x boundary all three queries round to the same uncorrected grid coordinate, 257.
        constexpr Real k_belowOne = 0x1.fffffffffffffp-1;
        constexpr Real k_aboveOne = 0x1.0000000000001p0;
        if (!findSdfInterpolationCell(sdfCornerNodeIndices,
                                      nearestSdfGridNodeOffset,
                                      {k_belowOne, 0, 0},
                                      distantSdfGridOrigin,
                                      longSdfGridNodeCounts,
                                      1,
                                      1) ||
            sdfCornerNodeIndices[0] != 256 || nearestSdfGridNodeOffset.x != k_belowOne - 1 ||
            findSdfInterpolationCell(sdfCornerNodeIndices,
                                     nearestSdfGridNodeOffset,
                                     {1, 0, 0},
                                     distantSdfGridOrigin,
                                     longSdfGridNodeCounts,
                                     1,
                                     1) ||
            findSdfInterpolationCell(sdfCornerNodeIndices,
                                     nearestSdfGridNodeOffset,
                                     {k_aboveOne, 0, 0},
                                     distantSdfGridOrigin,
                                     longSdfGridNodeCounts,
                                     1,
                                     1))
        {
            return __LINE__;
        }
        // On either side of the internal face at x = 0 the containing cells have distinct sample indices.
        constexpr Real k_tiny = 0x1p-55;
        if (!findSdfInterpolationCell(sdfCornerNodeIndices,
                                      nearestSdfGridNodeOffset,
                                      {-k_tiny, 0, 0},
                                      distantSdfGridOrigin,
                                      longSdfGridNodeCounts,
                                      1,
                                      1) ||
            sdfCornerNodeIndices[0] != 255 || nearestSdfGridNodeOffset.x != -k_tiny ||
            !findSdfInterpolationCell(sdfCornerNodeIndices,
                                      nearestSdfGridNodeOffset,
                                      {k_tiny, 0, 0},
                                      distantSdfGridOrigin,
                                      longSdfGridNodeCounts,
                                      1,
                                      1) ||
            sdfCornerNodeIndices[0] != 256 || nearestSdfGridNodeOffset.x != k_tiny)
        {
            return __LINE__;
        }
        // Faces stay on the right-hand cell for spacings whose reciprocal rounds either down (3) or up (5).
        const FixedArray<int, 3> twoCellSdfNodeCounts{3, 2, 2};
        for (int sdfGridSpacing = 3; sdfGridSpacing <= 5; sdfGridSpacing += 2)
        {
            if (!findSdfInterpolationCell(sdfCornerNodeIndices,
                                          nearestSdfGridNodeOffset,
                                          {static_cast<Real>(sdfGridSpacing), 0, 0},
                                          {},
                                          twoCellSdfNodeCounts,
                                          sdfGridSpacing,
                                          1.0 / sdfGridSpacing) ||
                sdfCornerNodeIndices[0] != 1 || nearestSdfGridNodeOffset.x != 0)
            {
                return __LINE__;
            }
        }
        const FixedArray<int, 3> translatedSdfGridNodeCounts{52, 2, 2};
        if (!findSdfInterpolationCell(sdfCornerNodeIndices,
                                      nearestSdfGridNodeOffset,
                                      {-k_tiny, 0, 0},
                                      {-255, 0, 0},
                                      translatedSdfGridNodeCounts,
                                      5,
                                      0.2) ||
            sdfCornerNodeIndices[0] != 50 || nearestSdfGridNodeOffset.x != -k_tiny * 0.2 ||
            findSdfInterpolationCell(sdfCornerNodeIndices,
                                     nearestSdfGridNodeOffset,
                                     {},
                                     {-255, 0, 0},
                                     translatedSdfGridNodeCounts,
                                     5,
                                     0.2) ||
            findSdfInterpolationCell(sdfCornerNodeIndices,
                                     nearestSdfGridNodeOffset,
                                     {k_tiny, 0, 0},
                                     {-255, 0, 0},
                                     translatedSdfGridNodeCounts,
                                     5,
                                     0.2))
        {
            return __LINE__;
        }
        const FixedArray<int, 3> singleCellSdfNodeCounts{2, 2, 2};
        // Spacing 3 has an inexact reciprocal. The exactly represented end node still lies outside.
        if (findSdfInterpolationCell(
                sdfCornerNodeIndices, nearestSdfGridNodeOffset, {3, 0, 0}, {}, singleCellSdfNodeCounts, 3, 1.0 / 3.0))
        {
            return __LINE__;
        }
        const int physicalFaceResult = checkPhysicalSdfGridFaces();
        return physicalFaceResult == 0 ? checkBufferedSdfCellBounds() : physicalFaceResult;
    }

    FUNDEM_MATH_HD inline int checkLevelSetDetection()
    {
        // The local plane is x = 0.5. This unit quaternion maps local x onto world y.
        const Quaternion rotation{0.5, 0.5, 0.5, 0.5};
        const Real plane[8]{-0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5};
        Vec3 point, normal;
        Real overlap;
        if (!detectSphereLevelSetContact(point, normal, overlap, {4.5, -1.25, 3.25}, rotation,
                                         {-0.25, 0.25, 0.5}, plane, 1, 0.5) ||
            overlap != 0.25 || normal != Vec3::unitY() || point != Vec3{4.5, -1.625, 3.25})
        {
            return __LINE__;
        }
        if (!detectLevelSetNodeContact(point, normal, overlap, {4.5, -1.75, 3.25}, rotation,
                                       {0.25, 0.25, 0.5}, plane, 1) ||
            overlap != 0.25 || normal != Vec3::unitY() || point != Vec3{4.5, -1.625, 3.25})
        {
            return __LINE__;
        }
        const Vec3 surface{4.5, -1.5, 3.25};
        if (!detectLevelSetNodeContact(point, normal, overlap, surface, rotation, {0.5, 0.25, 0.5}, plane, 1) ||
            overlap != 0 || normal != Vec3::unitY() || point != surface)
        {
            return __LINE__;
        }
        if (detectLevelSetNodeContact(point, normal, overlap, {4.5, -1.25, 3.25}, rotation,
                                      {-0.25, 0.25, 0.5}, plane, 1) ||
            point != Vec3::zero() || normal != Vec3::zero() || overlap != 0)
        {
            return __LINE__;
        }
        // The exact oblique average is zero, but interpolation rounds to a positive distance of 2^-54 m.
        const Real a = 3 / detail::sqrt(20.0);
        const Real b = 1 / detail::sqrt(20.0);
        const Real oblique[8]{-a, -b, b, a, -a, -b, b, a};
        constexpr Real k_step = 0x1p-42;
        if (detectLevelSetNodeContact(point, normal, overlap, {}, rotation, {0.5, 0.5, 0.5}, oblique, 1) ||
            overlap != 0 ||
            detectLevelSetNodeContact(point, normal, overlap, {}, rotation, {0.5, -0.5 + k_step, 0.5}, oblique, 1) ||
            !detectLevelSetNodeContact(point, normal, overlap, {}, rotation, {0.5, 0.5 - k_step, 0.5}, oblique, 1) ||
            !(overlap > 0))
        {
            return __LINE__;
        }
        // Both query types must preserve even the smallest sampled compressions and reject gaps.
        const Real queryRadii[]{0, 0.25};
        const Real displacements[]{-k_step, -0x1p-53, 0, 0x1p-53, k_step};
        for (Real radius : queryRadii)
        {
            const Real tangentX = 0.5 + radius;
            for (Real displacement : displacements)
            {
                const Vec3 query{tangentX + displacement, 0.25, 0.5};
                const Vec3 nearestSdfGridNodeOffset{query.x > 0.5 ? query.x - 1 : query.x, query.y, query.z};
                const bool detected =
                    radius == 0
                        ? detectLevelSetNodeContact(
                              point, normal, overlap, query, rotation, nearestSdfGridNodeOffset, plane, 1)
                        : detectSphereLevelSetContact(
                              point, normal, overlap, query, rotation, nearestSdfGridNodeOffset, plane, 1, radius);
                if (detected != (displacement <= 0) || overlap != (displacement < 0 ? -displacement : 0))
                {
                    return __LINE__;
                }
            }
        }
        // Use a translated grid whose internal face is at x = 0.
        const Vec3 sdfGridOrigin{-256, 0, 0};
        const FixedArray<int, 3> sdfGridNodeCountsPerAxis{258, 2, 2};
        int sdfCornerNodeIndices[8];
        Vec3 nearestSdfGridNodeOffset;
        // This displacement is lost if the upper-node offset is converted to 1 - 2^-55.
        constexpr Real k_tiny = 0x1p-55;
        const Vec3 inside{-k_tiny, 0, 0};
        const Real leftSdfCellDistances[8]{-1, 0, -1, 0, -1, 0, -1, 0};
        const Real reversed[8]{1, 0, 1, 0, 1, 0, 1, 0};
        const Real sphereField[8]{-0.875, 0.125, -0.875, 0.125, -0.875, 0.125, -0.875, 0.125};
        if (!findSdfInterpolationCell(sdfCornerNodeIndices,
                                      nearestSdfGridNodeOffset,
                                      inside,
                                      sdfGridOrigin,
                                      sdfGridNodeCountsPerAxis,
                                      1,
                                      1) ||
            !detectLevelSetNodeContact(point,
                                       normal,
                                       overlap,
                                       inside,
                                       Quaternion::identity(),
                                       nearestSdfGridNodeOffset,
                                       leftSdfCellDistances,
                                       1) ||
            overlap != k_tiny || normal != Vec3::unitX() ||
            detectLevelSetNodeContact(
                point, normal, overlap, inside, Quaternion::identity(), nearestSdfGridNodeOffset, reversed, 1) ||
            !detectSphereLevelSetContact(point,
                                         normal,
                                         overlap,
                                         inside,
                                         Quaternion::identity(),
                                         nearestSdfGridNodeOffset,
                                         sphereField,
                                         1,
                                         0.125) ||
            overlap != k_tiny || normal != Vec3::unitX())
        {
            return __LINE__;
        }
        // A grid many cells from its local zero must preserve the sphere's subcell displacement.
        const Real axial[8]{0, 1, 0, 1, 0, 1, 0, 1};
        for (int step = -1; step <= 1; ++step)
        {
            const Vec3 center{0.1 + step * k_step, 0, 0};
            if (!findSdfInterpolationCell(sdfCornerNodeIndices,
                                          nearestSdfGridNodeOffset,
                                          center,
                                          sdfGridOrigin,
                                          sdfGridNodeCountsPerAxis,
                                          1,
                                          1) ||
                nearestSdfGridNodeOffset.x != center.x ||
                detectSphereLevelSetContact(
                    point, normal, overlap, center, Quaternion::identity(), nearestSdfGridNodeOffset, axial, 1, 0.1) !=
                    (step <= 0) ||
                overlap != (step < 0 ? k_step : 0))
            {
                return __LINE__;
            }
        }
        // In cell 256, rounding the full grid coordinate before subtracting 256 would lose this tangency.
        constexpr Real k_sdfGridSpacing = 1 + 0x1p-32;
        constexpr Real k_facePosition = 256 * k_sdfGridSpacing; // Scaling by a power of two is exact.
        const Vec3 sphereCenter{k_facePosition + 0.2, 0, 0};
        // The field increases by one metre across the cell. Its value follows from the distance to the face.
        const Real sphereRadius = (sphereCenter.x - k_facePosition) / k_sdfGridSpacing;
        if (!findSdfInterpolationCell(sdfCornerNodeIndices,
                                      nearestSdfGridNodeOffset,
                                      sphereCenter,
                                      {},
                                      sdfGridNodeCountsPerAxis,
                                      k_sdfGridSpacing,
                                      1 / k_sdfGridSpacing) ||
            sdfCornerNodeIndices[0] != 256 ||
            !detectSphereLevelSetContact(point,
                                         normal,
                                         overlap,
                                         sphereCenter,
                                         Quaternion::identity(),
                                         nearestSdfGridNodeOffset,
                                         axial,
                                         1 / k_sdfGridSpacing,
                                         sphereRadius) ||
            overlap != 0)
        {
            return __LINE__;
        }
        // At the node the distant samples have zero weight and cannot change the gap.
        const Real far[8]{1, 1e16, 1, 1e16, 1, 1e16, 1, 1e16};
        if (detectLevelSetNodeContact(point, normal, overlap, {}, rotation, {}, far, 1))
        {
            return __LINE__;
        }
        const Real flat[8]{-1, -1, -1, -1, -1, -1, -1, -1};
        point = normal = Vec3::one();
        overlap = 1;
        if (detectSphereLevelSetContact(point, normal, overlap, surface, rotation, {}, flat, 1, 0.5) ||
            point != Vec3::zero() || normal != Vec3::zero() || overlap != 0)
        {
            return __LINE__;
        }
        return 0;
    }

    inline void addDetectionSdfGrids(GeometryStorage& storage)
    {
        GeometryInput geometry;
        geometry.setGrid({}, {2, 2, 2}, 1);
        geometry.setSignedDistances(std::vector<Real>(8));
        storage.add(geometry);

        geometry.setGrid({2, -3, 5}, {3, 2, 2}, 0.5);
        std::vector<Real> samples(12);
        for (int z = 0; z < 2; ++z)
        {
            for (int y = 0; y < 2; ++y)
            {
                for (int x = 0; x < 3; ++x)
                {
                    samples[x + 3 * (y + 2 * z)] = x * y * z + x + 2 * y + 3 * z - 5;
                }
            }
        }
        geometry.setSignedDistances(std::move(samples));
        storage.add(geometry);
    }

    FUNDEM_MATH_HD inline int checkTrilinearContact(
        const Vec3& nearestSdfGridNodeOffset,
        const Real (&sdfCornerSignedDistances)[8],
        Real inverseSdfGridSpacing)
    {
        // At grid coordinates (1.25, 0.5, 0.25) the value and physical gradient follow from the polynomial above.
        const Vec3 query{2.625, -2.75, 5.125};
        const Vec3 expectedNormal = normalizedOrZero({2.25, 4.625, 7.25});
        Vec3 point, normal;
        Real overlap;
        if (nearestSdfGridNodeOffset != Vec3{0.25, 0.5, 0.25} ||
            !detectLevelSetNodeContact(point,
                                       normal,
                                       overlap,
                                       query,
                                       Quaternion::identity(),
                                       nearestSdfGridNodeOffset,
                                       sdfCornerSignedDistances,
                                       inverseSdfGridSpacing) ||
            !isNearlyEqual(overlap, 1.84375) || !isNearlyEqual(normal, expectedNormal) ||
            !isNearlyEqual(point, query + (0.5 * 1.84375) * expectedNormal))
        {
            return __LINE__;
        }
        // The same polynomial at (1.75, 0.75, 0.75) uses the upper node along every axis.
        const Vec3 sphereCenter{2.875, -2.625, 5.375};
        const Vec3 upperNormal = normalizedOrZero({3.125, 6.625, 8.625});
        if (!detectSphereLevelSetContact(point, normal, overlap, sphereCenter, Quaternion::identity(),
                                         {-0.25, -0.25, -0.25}, sdfCornerSignedDistances, inverseSdfGridSpacing, 2) ||
            overlap != 0.515625 || !isNearlyEqual(normal, upperNormal))
        {
            return __LINE__;
        }
        return 0;
    }

    inline int reportDetectionResult(int failedLine)
    {
        if (failedLine != 0)
        {
            std::fprintf(stderr, "Contact detection failed at %d\n", failedLine);
            return 1;
        }
        return 0;
    }
} // namespace fundem::test
