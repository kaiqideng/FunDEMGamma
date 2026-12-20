/// @file contactDetection.h
#pragma once

#include "geometry/types/LevelSetVerletEnvelope.h"
#include "math/Constants.h"
#include "math/FixedArray.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"

#include <limits>

namespace fundem
{
    namespace detail
    {
        inline constexpr Real k_squaredRadiusRoundoff = 8 * std::numeric_limits<Real>::epsilon();
        inline constexpr Real k_levelSetTransformRoundoff = 32 * std::numeric_limits<Real>::epsilon();

        /// Tests the closed radial and axial intervals of an envelope for an already transformed query.
        /// @param queryLocalPosition Query center in the slave's local frame [m].
        /// @param queryWorldPosition World query center used to bound transform roundoff [m].
        /// @param slavePosition World slave center used to bound transform roundoff [m].
        /// @param envelopeBounds Radial minimum and maximum followed by axial minimum and maximum [m].
        /// @param envelopeAxis Validated local axis of the envelope.
        /// @param envelopeBoundingRadius Radius used to scale local transform roundoff [m].
        /// @param queryRadius Extra query reach, zero for a precomputed sphere-center envelope [m].
        FUNDEM_MATH_HD inline bool overlapsLocalLevelSetEnvelope(
            const Vec3& queryLocalPosition,
            const Vec3& queryWorldPosition,
            const Vec3& slavePosition,
            const FixedArray<Real, 4>& envelopeBounds,
            LevelSetVerletEnvelopeAxis envelopeAxis,
            Real envelopeBoundingRadius,
            Real queryRadius) noexcept
        {
            const int axialIndex = static_cast<int>(envelopeAxis);
            const Real axialPosition = queryLocalPosition[axialIndex];
            const Real firstRadialPosition = queryLocalPosition[(axialIndex + 1) % 3];
            const Real secondRadialPosition = queryLocalPosition[(axialIndex + 2) % 3];
            const Real radialPosition = sqrt(
                firstRadialPosition * firstRadialPosition + secondRadialPosition * secondRadialPosition);
            const Real transformRoundoff = k_levelSetTransformRoundoff * (
                abs(queryWorldPosition.x) + abs(queryWorldPosition.y) + abs(queryWorldPosition.z) +
                abs(slavePosition.x) + abs(slavePosition.y) + abs(slavePosition.z));
            const Real localScale = max(envelopeBoundingRadius, max(abs(axialPosition), radialPosition));
            // Reserve for near-unit transforms and radial arithmetic.
            const Real orientationRoundoff = 32 * k_defaultTolerance * (localScale + queryRadius);
            const Real expandedQueryRadius = queryRadius + transformRoundoff + orientationRoundoff;
            return radialPosition + expandedQueryRadius >= envelopeBounds[0] &&
                   radialPosition - expandedQueryRadius <= envelopeBounds[1] &&
                   axialPosition + expandedQueryRadius >= envelopeBounds[2] &&
                   axialPosition - expandedQueryRadius <= envelopeBounds[3];
        }
    } // namespace detail

    /// Returns whether the mobile master owns this sphere-sphere or level-set pair.
    /// Use physical radii and original particle indices to preserve ownership across grid reconfiguration.
    FUNDEM_MATH_HD constexpr bool isContactPairOwner(
        int masterParticleIndex,
        int slaveParticleIndex,
        Real masterRadius,
        Real slaveRadius,
        Real slaveInverseMass) noexcept
    {
        return slaveInverseMass == 0 || masterRadius < slaveRadius ||
               (masterRadius == slaveRadius && masterParticleIndex < slaveParticleIndex);
    }

    /// Includes touching bounding spheres in the candidate set.
    FUNDEM_MATH_HD constexpr bool hasBoundingSphereOverlap(
        const Vec3& firstPosition,
        const Vec3& secondPosition,
        Real firstRadius,
        Real secondRadius) noexcept
    {
        const Real radiusSum = firstRadius + secondRadius;
        // Allow for rounding in the center difference, dot product and squared radius sum at tangency.
        return distanceSquared(firstPosition, secondPosition) <=
               (radiusSum * radiusSum) * (1 + detail::k_squaredRadiusRoundoff);
    }

    /// Tests whether the master surface-node sphere can reach the slave's finite SDF grid.
    /// @param masterPosition World center of the master particle [m].
    /// @param slavePosition World center of the selected slave image [m].
    /// @param slaveOrientation Unit orientation from the slave frame to the world.
    /// @param sdfGridOrigin First grid node in the slave frame [m].
    /// @param sdfGridNodeCountsPerAxis Node counts along the grid axes.
    /// @param sdfGridSpacing Distance between grid nodes [m].
    /// @param masterBoundingRadius Radius enclosing the master surface nodes [m].
    FUNDEM_MATH_HD inline bool overlapsSlaveSdfGridBounds(
        const Vec3& masterPosition,
        const Vec3& slavePosition,
        const Quaternion& slaveOrientation,
        const Vec3& sdfGridOrigin,
        const FixedArray<int, 3>& sdfGridNodeCountsPerAxis,
        Real sdfGridSpacing,
        Real masterBoundingRadius) noexcept
    {
        const Vec3 masterPositionInSlaveFrame = inverseRotateUnit(slaveOrientation, masterPosition - slavePosition);
        // Narrow-phase nodes are transformed and translated in world coordinates before entering the slave frame.
        const Real worldCoordinateScale =
            detail::abs(masterPosition.x) + detail::abs(masterPosition.y) + detail::abs(masterPosition.z)
            + detail::abs(slavePosition.x) + detail::abs(slavePosition.y) + detail::abs(slavePosition.z);
        const Real transformRoundoff =
            detail::k_levelSetTransformRoundoff * (worldCoordinateScale + masterBoundingRadius);
        // Both orientations satisfy the rigid-body unit-norm tolerance.
        const Real paddedRadius = masterBoundingRadius * (1 + 32 * k_defaultTolerance) + transformRoundoff;

        Real squaredDistanceToSdfGrid = 0;
        for (int axis = 0; axis < 3; ++axis)
        {
            const Real lastSdfNodeIndex = static_cast<Real>(sdfGridNodeCountsPerAxis[axis] - 1);
            const Real lastSdfNodeCoordinate = detail::fma(lastSdfNodeIndex, sdfGridSpacing, sdfGridOrigin[axis]);
            const Real distanceOutsideSdfGrid = detail::max(
                sdfGridOrigin[axis] - masterPositionInSlaveFrame[axis],
                masterPositionInSlaveFrame[axis] - lastSdfNodeCoordinate);
            const Real distanceToSdfGrid = detail::max(0, distanceOutsideSdfGrid);
            squaredDistanceToSdfGrid += distanceToSdfGrid * distanceToSdfGrid;
        }
        return squaredDistanceToSdfGrid <= paddedRadius * paddedRadius * (1 + detail::k_squaredRadiusRoundoff);
    }

    /// Returns the pair mass for damping [kg]. Two infinite-mass particles contribute zero.
    FUNDEM_MATH_HD constexpr Real computeEffectiveMass(Real masterInverseMass, Real slaveInverseMass) noexcept
    {
        const Real inverseMassSum = masterInverseMass + slaveInverseMass;
        return inverseMassSum > 0 ? 1 / inverseMassSum : 0;
    }

    /// Assigns the pair mass [kg] by penetrating node area. Pass zero area for a touching node.
    FUNDEM_MATH_HD constexpr Real computeLevelSetNodeEffectiveMass(
        Real pairEffectiveMass,
        Real penetratingNodeArea,
        Real totalPenetratingNodeArea) noexcept
    {
        return totalPenetratingNodeArea > 0 ? pairEffectiveMass * (penetratingNodeArea / totalPenetratingNodeArea) : 0;
    }

    /// Counts touching and overlapping spheres using the physical radii, without candidate padding.
    /// Coincident centers have no unique contact normal.
    FUNDEM_MATH_HD constexpr bool hasSphereSphereContact(
        Real centerDistanceSquared, Real radiusSumSquared) noexcept
    {
        return centerDistanceSquared != 0 && centerDistanceSquared <= radiusSumSquared;
    }

    /// Detects touching or penetrating spheres. Coincident centers have no unique normal.
    /// On success, returns the world midpoint of the facing surfaces and the unit normal from slave to master.
    /// On a miss, clears the point, normal, overlap [m] and effective radius [m].
    /// @param[out] contactPoint Midpoint of the facing sphere surfaces in world coordinates [m].
    /// @param[out] contactNormal Unit direction from the slave center to the master center.
    /// @param[out] overlap Penetration depth [m].
    /// @param[out] effectiveRadius Reduced sphere radius [m].
    FUNDEM_MATH_HD inline bool detectSphereSphereContact(
        Vec3& contactPoint,
        Vec3& contactNormal,
        Real& overlap,
        Real& effectiveRadius,
        const Vec3& masterPosition,
        const Vec3& slavePosition,
        Real masterRadius,
        Real slaveRadius) noexcept
    {
        const Vec3 centerSeparation = masterPosition - slavePosition;
        const Real centerDistanceSquared = normSquared(centerSeparation);
        const Real radiusSum = masterRadius + slaveRadius;
        const Real radiusSumSquared = radiusSum * radiusSum;
        if (!hasSphereSphereContact(centerDistanceSquared, radiusSumSquared))
        {
            contactPoint = contactNormal = Vec3::zero();
            overlap = effectiveRadius = 0;
            return false;
        }

        const Real centerDistance = detail::sqrt(centerDistanceSquared);
        // The coincident-center branch above excludes a zero center distance.
        contactNormal = centerSeparation / centerDistance;
        overlap = detail::max(Real{0}, radiusSum - centerDistance);
        contactPoint = slavePosition + (slaveRadius - 0.5 * overlap) * contactNormal;
        // Sphere::isValid() requires both radii to be positive.
        effectiveRadius = masterRadius * slaveRadius / radiusSum;
        return true;
    }

    /// Finds the SDF interpolation cell for a point in the level set's local frame.
    /// @param[out] sdfCornerNodeIndices Geometry-local sample indices in x-fastest order (000, 100, 010, ..., 111).
    /// @param[out] nearestSdfGridNodeOffset Signed offsets from the nearest nodes in grid spacings.
    /// A negative offset starts at the upper node. Zero belongs to the cell starting at the node.
    /// Returns false outside the half-open cell domain and leaves both outputs unchanged.
    FUNDEM_MATH_HD inline bool findSdfInterpolationCell(
        int (&sdfCornerNodeIndices)[8],
        Vec3& nearestSdfGridNodeOffset,
        const Vec3& queryLocalPosition,
        const Vec3& sdfGridOrigin,
        const FixedArray<int, 3>& sdfGridNodeCountsPerAxis,
        Real sdfGridSpacing,
        Real inverseSdfGridSpacing) noexcept
    {
        const Vec3 sdfGridCoordinates = (queryLocalPosition - sdfGridOrigin) * inverseSdfGridSpacing;
        int sdfCellCoordinates[3];
        Vec3 signedSdfGridNodeOffset;
        for (int axis = 0; axis < 3; ++axis)
        {
            // Reject remote points before int conversion. An interior point can round to the last node.
            const int lastSdfNodeIndex = sdfGridNodeCountsPerAxis[axis] - 1;
            if (!(sdfGridCoordinates[axis] >= 0 && sdfGridCoordinates[axis] < sdfGridNodeCountsPerAxis[axis]))
            {
                return false;
            }
            // Anchor midpoint ties at the lower node. Use the physical face even for inexact reciprocals.
            const int lowerSdfNodeIndex = static_cast<int>(sdfGridCoordinates[axis]);
            const int nearestSdfNodeIndex =
                lowerSdfNodeIndex + (sdfGridCoordinates[axis] - lowerSdfNodeIndex > 0.5 ? 1 : 0);
            const Real sdfNodeCoordinate =
                detail::fma(static_cast<Real>(nearestSdfNodeIndex), sdfGridSpacing, sdfGridOrigin[axis]);
            signedSdfGridNodeOffset[axis] = (queryLocalPosition[axis] - sdfNodeCoordinate) * inverseSdfGridSpacing;
            const int sdfCellIndex = signedSdfGridNodeOffset[axis] < 0 ? nearestSdfNodeIndex - 1 : nearestSdfNodeIndex;
            if (sdfCellIndex < 0 || sdfCellIndex >= lastSdfNodeIndex)
            {
                return false;
            }
            sdfCellCoordinates[axis] = sdfCellIndex;
        }

        const int x = sdfCellCoordinates[0];
        const int y = sdfCellCoordinates[1];
        const int z = sdfCellCoordinates[2];
        nearestSdfGridNodeOffset = signedSdfGridNodeOffset;
        // GeometryStorage::add checks that all samples for this shape fit in the int index range.
        const int sdfRowStride = sdfGridNodeCountsPerAxis[0];
        const int sdfPlaneStride = sdfRowStride * sdfGridNodeCountsPerAxis[1];
        const int firstSdfCornerIndex = z * sdfPlaneStride + y * sdfRowStride + x;
        sdfCornerNodeIndices[0] = firstSdfCornerIndex;
        sdfCornerNodeIndices[1] = firstSdfCornerIndex + 1;
        sdfCornerNodeIndices[2] = firstSdfCornerIndex + sdfRowStride;
        sdfCornerNodeIndices[3] = firstSdfCornerIndex + sdfRowStride + 1;
        sdfCornerNodeIndices[4] = firstSdfCornerIndex + sdfPlaneStride;
        sdfCornerNodeIndices[5] = firstSdfCornerIndex + sdfPlaneStride + 1;
        sdfCornerNodeIndices[6] = firstSdfCornerIndex + sdfPlaneStride + sdfRowStride;
        sdfCornerNodeIndices[7] = firstSdfCornerIndex + sdfPlaneStride + sdfRowStride + 1;
        return true;
    }

    /// Locates the slave SDF interpolation cell for a sphere center or surface node in world coordinates.
    /// Use a query radius of zero for a surface node.
    /// @param[out] sdfCornerNodeIndices Geometry-local sample indices in x-fastest order, unchanged on a miss.
    /// @param[out] nearestSdfGridNodeOffset Signed offsets in SDF grid spacings, unchanged on a miss.
    /// @param sphereContactEnvelopeBounds Optional local intervals enclosing all eligible sphere-center cells [m].
    /// @param envelopeAxis Validated local envelope axis when bounds are supplied.
    FUNDEM_MATH_HD inline bool findSdfContactCell(
        int (&sdfCornerNodeIndices)[8],
        Vec3& nearestSdfGridNodeOffset,
        const Vec3& queryWorldPosition,
        const Vec3& slavePosition,
        const Quaternion& slaveOrientation,
        const Vec3& sdfGridOrigin,
        const FixedArray<int, 3>& sdfGridNodeCountsPerAxis,
        Real sdfGridSpacing,
        Real inverseSdfGridSpacing,
        Real queryRadius,
        Real slaveSearchBoundingRadius,
        const FixedArray<Real, 4>* sphereContactEnvelopeBounds = nullptr,
        LevelSetVerletEnvelopeAxis envelopeAxis = LevelSetVerletEnvelopeAxis::None) noexcept
    {
        if (!hasBoundingSphereOverlap(queryWorldPosition, slavePosition, queryRadius, slaveSearchBoundingRadius))
        {
            return false;
        }
        const Vec3 queryLocalPosition = inverseRotateUnit(slaveOrientation, queryWorldPosition - slavePosition);
        if (sphereContactEnvelopeBounds != nullptr &&
            (*sphereContactEnvelopeBounds)[0] <= (*sphereContactEnvelopeBounds)[1] &&
            !detail::overlapsLocalLevelSetEnvelope(
                queryLocalPosition, queryWorldPosition, slavePosition, *sphereContactEnvelopeBounds,
                envelopeAxis, slaveSearchBoundingRadius, 0))
        {
            return false;
        }
        return findSdfInterpolationCell(
            sdfCornerNodeIndices, nearestSdfGridNodeOffset,
            queryLocalPosition, sdfGridOrigin, sdfGridNodeCountsPerAxis,
            sdfGridSpacing, inverseSdfGridSpacing);
    }

    namespace detail
    {
        /// Interpolates from the nearest endpoint using its signed offset in grid spacings.
        FUNDEM_MATH_HD constexpr Real interpolateSignedDistance(Real lowerSignedDistance,
                                                                Real upperSignedDistance,
                                                                Real nearestSdfGridNodeOffset) noexcept
        {
            // A tiny negative offset would disappear if converted to a fraction by adding one.
            const Real nearestSignedDistance = nearestSdfGridNodeOffset < 0 ? upperSignedDistance : lowerSignedDistance;
            return nearestSignedDistance + nearestSdfGridNodeOffset * (upperSignedDistance - lowerSignedDistance);
        }

        /// Samples the trilinear distance and differentiates the same interpolant for the outward world normal.
        /// @param[out] contactNormal World surface normal, zero on a miss.
        /// @param[out] overlap Penetration depth, zero on a miss [m].
        FUNDEM_MATH_HD inline bool sampleLevelSetContact(
            Vec3& contactNormal,
            Real& overlap,
            const Quaternion& levelSetOrientation,
            const Vec3& nearestSdfGridNodeOffset,
            const Real (&sdfCornerSignedDistances)[8],
            Real inverseSdfGridSpacing,
            Real queryRadius) noexcept
        {
            const Real x = nearestSdfGridNodeOffset.x;
            const Real y = nearestSdfGridNodeOffset.y;
            const Real z = nearestSdfGridNodeOffset.z;
            // Interpolate along x on each of the four edges, then along y on the two z faces.
            const Real edge00 = interpolateSignedDistance(sdfCornerSignedDistances[0], sdfCornerSignedDistances[1], x);
            const Real edge10 = interpolateSignedDistance(sdfCornerSignedDistances[2], sdfCornerSignedDistances[3], x);
            const Real edge01 = interpolateSignedDistance(sdfCornerSignedDistances[4], sdfCornerSignedDistances[5], x);
            const Real edge11 = interpolateSignedDistance(sdfCornerSignedDistances[6], sdfCornerSignedDistances[7], x);
            const Real face0 = interpolateSignedDistance(edge00, edge10, y);
            const Real face1 = interpolateSignedDistance(edge01, edge11, y);
            overlap = queryRadius - interpolateSignedDistance(face0, face1, z);
            if (overlap < 0)
            {
                contactNormal = Vec3::zero();
                overlap = 0;
                return false;
            }

            const Real dx0 = interpolateSignedDistance(
                sdfCornerSignedDistances[1] - sdfCornerSignedDistances[0],
                sdfCornerSignedDistances[3] - sdfCornerSignedDistances[2], y);
            const Real dx1 = interpolateSignedDistance(
                sdfCornerSignedDistances[5] - sdfCornerSignedDistances[4],
                sdfCornerSignedDistances[7] - sdfCornerSignedDistances[6], y);
            const Vec3 localGradient = inverseSdfGridSpacing * Vec3{
                interpolateSignedDistance(dx0, dx1, z),
                interpolateSignedDistance(edge10 - edge00, edge11 - edge01, z),
                face1 - face0};
            contactNormal = rotateUnit(levelSetOrientation, localGradient);
            if (!tryNormalize(contactNormal))
            {
                contactNormal = Vec3::zero();
                overlap = 0;
                return false;
            }
            return true;
        }
    } // namespace detail

    /// Detects a sphere against the sampled slave level set and bisects the penetration segment.
    /// Supply the signed node offsets and eight distances [m] for the sphere center. A miss clears all outputs.
    /// @param[out] contactPoint World midpoint of the sphere–surface penetration segment [m].
    /// @param[out] contactNormal Unit outward normal of the slave field in world coordinates.
    /// @param[out] overlap Sphere penetration depth [m].
    FUNDEM_MATH_HD inline bool detectSphereLevelSetContact(
        Vec3& contactPoint,
        Vec3& contactNormal,
        Real& overlap,
        const Vec3& spherePosition,
        const Quaternion& levelSetOrientation,
        const Vec3& nearestSdfGridNodeOffset,
        const Real (&sdfCornerSignedDistances)[8],
        Real inverseSdfGridSpacing,
        Real sphereRadius) noexcept
    {
        if (!detail::sampleLevelSetContact(
            contactNormal, overlap,
            levelSetOrientation, nearestSdfGridNodeOffset, sdfCornerSignedDistances,
            inverseSdfGridSpacing, sphereRadius))
        {
            contactPoint = Vec3::zero();
            return false;
        }
        contactPoint = spherePosition - (sphereRadius - 0.5 * overlap) * contactNormal;
        return true;
    }

    /// Detects a master surface node against the sampled slave level set. The point bisects the penetration segment.
    /// Supply the signed node offsets and eight distances [m] for the surface node. A miss clears all outputs.
    /// @param[out] contactPoint World midpoint of the node penetration segment [m].
    /// @param[out] contactNormal Unit outward normal of the slave field in world coordinates.
    /// @param[out] overlap Node penetration depth [m].
    FUNDEM_MATH_HD inline bool detectLevelSetNodeContact(
        Vec3& contactPoint,
        Vec3& contactNormal,
        Real& overlap,
        const Vec3& surfaceNodeWorldPosition,
        const Quaternion& levelSetOrientation,
        const Vec3& nearestSdfGridNodeOffset,
        const Real (&sdfCornerSignedDistances)[8],
        Real inverseSdfGridSpacing) noexcept
    {
        if (!detail::sampleLevelSetContact(
            contactNormal, overlap,
            levelSetOrientation, nearestSdfGridNodeOffset, sdfCornerSignedDistances,
            inverseSdfGridSpacing, 0))
        {
            contactPoint = Vec3::zero();
            return false;
        }
        contactPoint = surfaceNodeWorldPosition + (0.5 * overlap) * contactNormal;
        return true;
    }
} // namespace fundem
