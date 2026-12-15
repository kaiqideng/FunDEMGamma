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
        // 2^2 + 3^2 + 6^2 = 7^2. These scaled coordinates and both radii are exactly representable.
        constexpr Real k_scale = 0x1.f7d6ee5e2d6p-4;
        constexpr Real k_step = 0x1p-42;
        const Vec3 oblique{2 * k_scale, 3 * k_scale, 6 * k_scale};
        const Real radius = 3.5 * k_scale;
        if (!detectSphereSphereContact(point, normal, overlap, effectiveRadius, {}, oblique, radius, radius) ||
            overlap != 0 ||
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
    FUNDEM_MATH_HD inline int checkPhysicalGridFaces()
    {
        const FixedArray<int, 3> counts{3, 2, 2};
        const Real spacings[]{0.013, 0.055};
        for (Real spacing : spacings)
        {
            const Real inverseSpacing = 1 / spacing; // Both test spacings are positive.
            const Real upperFace = 2 * spacing;
            const Real positions[]{::nextafter(spacing, 0.0), spacing, ::nextafter(spacing, upperFace),
                                   ::nextafter(upperFace, spacing), upperFace, ::nextafter(upperFace, 1.0)};
            for (int query = 0; query < 6; ++query)
            {
                const Vec3 center{positions[query], 0, 0};
                int corners[8];
                Vec3 fraction;
                const bool found = findLevelSetCell(corners, fraction, center, {}, counts, spacing, inverseSpacing);
                if (found != (query < 4))
                {
                    return __LINE__;
                }
                if (!found)
                {
                    continue;
                }
                if (corners[0] != (query == 0 ? 0 : 1) || (query == 1 && fraction.x != 0) ||
                    (query != 1 && !(fraction.x > 0 && fraction.x < 1)))
                {
                    return __LINE__;
                }
                Real distances[8];
                for (int corner = 0; corner < 8; ++corner)
                {
                    const int x = corners[corner] % counts[0];
                    distances[corner] = (x == 1 ? -0.5 : 0.5) * spacing;
                }
                Vec3 point, normal;
                Real overlap;
                const Real expectedOverlap = 1.5 * spacing - detail::abs(center.x - spacing);
                if (!detectSphereLevelSetContact(point, normal, overlap, center, Quaternion::identity(),
                                                 fraction, distances, inverseSpacing, spacing) ||
                    normal != (query == 0 ? -Vec3::unitX() : Vec3::unitX()) ||
                    !isNearlyEqual(overlap, expectedOverlap))
                {
                    return __LINE__;
                }
            }
        }
        // With origin = -h the third face is exactly 2*h. Rounding 3*h first moves it one double to the right.
        constexpr Real k_spacing = 0.1;
        const Vec3 origin{-k_spacing, 0, 0};
        const Vec3 face{2 * k_spacing, 0, 0};
        const FixedArray<int, 3> internalFaceGrid{5, 2, 2};
        const FixedArray<int, 3> upperFaceGrid{4, 2, 2};
        int corners[8];
        Vec3 fraction;
        if (!findLevelSetCell(corners, fraction, face, origin, internalFaceGrid, k_spacing, 10) ||
            corners[0] != 3 || fraction.x != 0 ||
            findLevelSetCell(corners, fraction, face, origin, upperFaceGrid, k_spacing, 10))
        {
            return __LINE__;
        }
        return 0;
    }

    /// Checks buffered queries at a rotated finite grid face and a sign-equivalent reference quaternion.
    FUNDEM_MATH_HD inline int checkLevelSetParticleVerletCellBounds()
    {
        const Vec3 slavePosition{1.e6, -1.e6, 1.e6};
        const Quaternion slaveOrientation{0.5, 0.5, 0.5, 0.5};
        const FixedArray<int, 3> counts{3, 3, 3};
        const Vec3 outsideNode = slavePosition + rotateUnit(slaveOrientation, {2.03125, 0.5, 0.5});
        FixedArray<int, 3> lowerCell{}, upperCell{};
        if (!computeLevelSetParticleContactCellBounds(
                lowerCell, upperCell, outsideNode, slavePosition, slaveOrientation, {}, counts, 1, 1, 0.0625) ||
            lowerCell[0] != 1 || upperCell[0] != 1 ||
            computeLevelSetParticleContactCellBounds(
                lowerCell, upperCell, outsideNode, slavePosition, slaveOrientation, {}, counts, 1, 1, 0.015625))
        {
            return __LINE__;
        }

        const Real contactCorners[8]{0, 1, 1, 1, 1, 1, 1, 1};
        const Real separatedCorners[8]{0.25, 1, 1, 1, 1, 1, 1, 1};
        if (!canLevelSetParticleContactCellContainContact(contactCorners) ||
            canLevelSetParticleContactCellContainContact(separatedCorners) ||
            computeLevelSetParticleVerletPointDisplacement(
                slavePosition, slavePosition, slaveOrientation, -slaveOrientation, 1) != 0)
        {
            return __LINE__;
        }
        return 0;
    }

    FUNDEM_MATH_HD inline int checkCellBoundaries()
    {
        const FixedArray<int, 3> counts{3, 2, 2};
        const Vec3 origin{2, -3, 5};
        int corners[8]{};
        Vec3 fraction;
        if (!findLevelSetCell(corners, fraction, origin, origin, counts, 0.5, 2) || fraction != Vec3::zero())
        {
            return __LINE__;
        }
        const int expected[8]{0, 1, 3, 4, 6, 7, 9, 10};
        const Vec3 savedFraction{0.25, 0.5, 0.75};
        fraction = savedFraction;
        for (int axis = 0; axis < 3; ++axis)
        {
            for (int side = 0; side < 2; ++side)
            {
                Vec3 outside = origin;
                outside[axis] += side == 0 ? -0.125 : 0.5 * (counts[axis] - 1);
                if (findLevelSetCell(corners, fraction, outside, origin, counts, 0.5, 2) || fraction != savedFraction)
                {
                    return __LINE__;
                }
                for (int cornerIndex = 0; cornerIndex < 8; ++cornerIndex)
                {
                    if (corners[cornerIndex] != expected[cornerIndex])
                    {
                        return __LINE__;
                    }
                }
            }
        }
        const FixedArray<int, 3> longGrid{258, 2, 2};
        const Vec3 remoteOrigin{-256, 0, 0};
        // At the upper x boundary all three queries round to the same uncorrected grid coordinate, 257.
        constexpr Real k_belowOne = 0x1.fffffffffffffp-1;
        constexpr Real k_aboveOne = 0x1.0000000000001p0;
        if (!findLevelSetCell(corners, fraction, {k_belowOne, 0, 0}, remoteOrigin, longGrid, 1, 1) ||
            corners[0] != 256 || fraction.x != k_belowOne ||
            findLevelSetCell(corners, fraction, {1, 0, 0}, remoteOrigin, longGrid, 1, 1) ||
            findLevelSetCell(corners, fraction, {k_aboveOne, 0, 0}, remoteOrigin, longGrid, 1, 1))
        {
            return __LINE__;
        }
        // On either side of the internal face at x = 0 the containing cells have distinct sample indices.
        constexpr Real k_tiny = 0x1p-55;
        if (!findLevelSetCell(corners, fraction, {-k_tiny, 0, 0}, remoteOrigin, longGrid, 1, 1) ||
            corners[0] != 255 || !(fraction.x < 1) ||
            !findLevelSetCell(corners, fraction, {k_tiny, 0, 0}, remoteOrigin, longGrid, 1, 1) ||
            corners[0] != 256 || fraction.x != k_tiny)
        {
            return __LINE__;
        }
        // Faces stay on the right-hand cell for spacings whose reciprocal rounds either down (3) or up (5).
        const FixedArray<int, 3> twoCells{3, 2, 2};
        for (int spacing = 3; spacing <= 5; spacing += 2)
        {
            if (!findLevelSetCell(corners, fraction, {static_cast<Real>(spacing), 0, 0}, {}, twoCells, spacing, 1.0 / spacing) ||
                corners[0] != 1 || fraction.x != 0)
            {
                return __LINE__;
            }
        }
        const FixedArray<int, 3> translatedGrid{52, 2, 2};
        if (!findLevelSetCell(corners, fraction, {-k_tiny, 0, 0}, {-255, 0, 0}, translatedGrid, 5, 0.2) ||
            corners[0] != 50 || !(fraction.x < 1) ||
            findLevelSetCell(corners, fraction, {}, {-255, 0, 0}, translatedGrid, 5, 0.2) ||
            findLevelSetCell(corners, fraction, {k_tiny, 0, 0}, {-255, 0, 0}, translatedGrid, 5, 0.2))
        {
            return __LINE__;
        }
        const FixedArray<int, 3> singleCell{2, 2, 2};
        // Spacing 3 has an inexact reciprocal. The exactly represented end node still lies outside.
        if (findLevelSetCell(corners, fraction, {3, 0, 0}, {}, singleCell, 3, 1.0 / 3.0))
        {
            return __LINE__;
        }
        const int physicalFaceResult = checkPhysicalGridFaces();
        return physicalFaceResult == 0 ? checkLevelSetParticleVerletCellBounds() : physicalFaceResult;
    }

    FUNDEM_MATH_HD inline int checkLevelSetDetection()
    {
        // The local plane is x = 0.5. This unit quaternion maps local x onto world y.
        const Quaternion rotation{0.5, 0.5, 0.5, 0.5};
        const Real plane[8]{-0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5};
        Vec3 point, normal;
        Real overlap;
        if (!detectSphereLevelSetContact(point, normal, overlap, {4.5, -1.25, 3.25}, rotation,
                                         {0.75, 0.25, 0.5}, plane, 1, 0.5) ||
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
                                      {0.75, 0.25, 0.5}, plane, 1) ||
            point != Vec3::zero() || normal != Vec3::zero() || overlap != 0)
        {
            return __LINE__;
        }
        // Exactly on an oblique plane. Opposite corners cancel in the exact trilinear average.
        const Real a = 3 / detail::sqrt(20.0);
        const Real b = 1 / detail::sqrt(20.0);
        const Real oblique[8]{-a, -b, b, a, -a, -b, b, a};
        constexpr Real k_step = 0x1p-42;
        if (!detectLevelSetNodeContact(point, normal, overlap, {}, rotation, {0.5, 0.5, 0.5}, oblique, 1) ||
            overlap != 0 ||
            detectLevelSetNodeContact(point, normal, overlap, {}, rotation, {0.5, 0.5 + k_step, 0.5}, oblique, 1) ||
            !detectLevelSetNodeContact(point, normal, overlap, {}, rotation, {0.5, 0.5 - k_step, 0.5}, oblique, 1) ||
            !(overlap > 0))
        {
            return __LINE__;
        }
        // One ulp on either side of a sampled plane is within interpolation roundoff.
        // Both query types must still resolve the larger physical compression and gap.
        const Real queryRadii[]{0, 0.25};
        const Real displacements[]{-k_step, -0x1p-53, 0, 0x1p-53, k_step};
        for (Real radius : queryRadii)
        {
            const Real tangentX = 0.5 + radius;
            for (Real displacement : displacements)
            {
                const Vec3 query{tangentX + displacement, 0.25, 0.5};
                const bool detected = radius == 0
                    ? detectLevelSetNodeContact(point, normal, overlap, query, rotation, query, plane, 1)
                    : detectSphereLevelSetContact(point, normal, overlap, query, rotation, query, plane, 1, radius);
                if (detected != (displacement != k_step) || overlap != (displacement == -k_step ? k_step : 0))
                {
                    return __LINE__;
                }
            }
        }
        // A grid many cells from its local zero must preserve the sphere's subcell displacement.
        const Real axial[8]{0, 1, 0, 1, 0, 1, 0, 1};
        const Vec3 origin{-256, 0, 0};
        const FixedArray<int, 3> counts{258, 2, 2};
        int corners[8];
        Vec3 fraction;
        for (int step = -1; step <= 1; ++step)
        {
            const Vec3 center{0.1 + step * k_step, 0, 0};
            if (!findLevelSetCell(corners, fraction, center, origin, counts, 1, 1) ||
                fraction.x != center.x ||
                detectSphereLevelSetContact(point, normal, overlap, center, Quaternion::identity(), fraction,
                                            axial, 1, 0.1) != (step <= 0) ||
                overlap != (step < 0 ? k_step : 0))
            {
                return __LINE__;
            }
        }
        // In cell 256, rounding the full grid coordinate before subtracting 256 would lose this tangency.
        constexpr Real k_spacing = 1 + 0x1p-32;
        constexpr Real k_facePosition = 256 * k_spacing; // Scaling by a power of two is exact.
        const Vec3 sphereCenter{k_facePosition + 0.2, 0, 0};
        // The field increases by one metre across the cell. Its value follows from the distance to the face.
        const Real sphereRadius = (sphereCenter.x - k_facePosition) / k_spacing;
        if (!findLevelSetCell(corners, fraction, sphereCenter, {}, counts, k_spacing, 1 / k_spacing) ||
            corners[0] != 256 || !detectSphereLevelSetContact(point, normal, overlap, sphereCenter, Quaternion::identity(),
                fraction, axial, 1 / k_spacing, sphereRadius) || overlap != 0)
        {
            return __LINE__;
        }
        // The far samples have zero interpolation weight at this node and must not widen its contact band.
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

    inline void addDetectionGrids(GeometryStorage& storage)
    {
        GeometryInput geometry;
        geometry.setGrid({}, {2, 2, 2}, 1);
        geometry.setSignedDistances(std::vector<SignedDistance>(8));
        storage.add(geometry);

        geometry.setGrid({2, -3, 5}, {3, 2, 2}, 0.5);
        std::vector<SignedDistance> samples(12);
        for (int z = 0; z < 2; ++z)
        {
            for (int y = 0; y < 2; ++y)
            {
                for (int x = 0; x < 3; ++x)
                {
                    samples[x + 3 * (y + 2 * z)].setValue(x * y * z + x + 2 * y + 3 * z - 5);
                }
            }
        }
        geometry.setSignedDistances(std::move(samples));
        storage.add(geometry);
    }

    FUNDEM_MATH_HD inline int checkTrilinearContact(
        const Vec3& fraction,
        const Real (&distances)[8],
        Real inverseSpacing)
    {
        // At grid coordinates (1.25, 0.5, 0.25) the value and physical gradient follow from the polynomial above.
        const Vec3 query{2.625, -2.75, 5.125};
        const Vec3 expectedNormal = normalizedOrZero({2.25, 4.625, 7.25});
        Vec3 point, normal;
        Real overlap;
        if (fraction != Vec3{0.25, 0.5, 0.25} ||
            !detectLevelSetNodeContact(point, normal, overlap, query, Quaternion::identity(), fraction, distances,
                                       inverseSpacing) ||
            !isNearlyEqual(overlap, 1.84375) || !isNearlyEqual(normal, expectedNormal) ||
            !isNearlyEqual(point, query + (0.5 * 1.84375) * expectedNormal))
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
