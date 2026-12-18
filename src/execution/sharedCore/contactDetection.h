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
        inline constexpr Real k_gridBoundsTransformRoundoff = 32 * std::numeric_limits<Real>::epsilon();

        /// Tests the closed radial and axial intervals of an envelope for an already transformed query.
        /// @param localPosition Query center in the slave's local frame [m].
        /// @param queryPosition World query center used to bound transform roundoff [m].
        /// @param slavePosition World slave center used to bound transform roundoff [m].
        /// @param bounds Radial minimum and maximum followed by axial minimum and maximum [m].
        /// @param envelopeAxis Validated local axis of the envelope.
        /// @param boundingRadius Radius used to scale local transform roundoff [m].
        /// @param queryRadius Extra query reach, zero for a precomputed sphere-center envelope [m].
        FUNDEM_MATH_HD inline bool overlapsLocalLevelSetEnvelope(
            const Vec3& localPosition,
            const Vec3& queryPosition,
            const Vec3& slavePosition,
            const FixedArray<Real, 4>& bounds,
            LevelSetVerletEnvelopeAxis envelopeAxis,
            Real boundingRadius,
            Real queryRadius) noexcept
        {
            const int axialIndex = static_cast<int>(envelopeAxis);
            const Real axialPosition = localPosition[axialIndex];
            const Real firstRadialPosition = localPosition[(axialIndex + 1) % 3];
            const Real secondRadialPosition = localPosition[(axialIndex + 2) % 3];
            const Real radialPosition = sqrt(
                firstRadialPosition * firstRadialPosition + secondRadialPosition * secondRadialPosition);
            const Real transformRoundoff = k_gridBoundsTransformRoundoff * (
                abs(queryPosition.x) + abs(queryPosition.y) + abs(queryPosition.z) +
                abs(slavePosition.x) + abs(slavePosition.y) + abs(slavePosition.z));
            const Real localScale = max(boundingRadius, max(abs(axialPosition), radialPosition));
            // Reserve for near-unit transforms and radial arithmetic.
            const Real orientationRoundoff = 32 * k_defaultTolerance * (localScale + queryRadius);
            const Real reach = queryRadius + transformRoundoff + orientationRoundoff;
            return radialPosition + reach >= bounds[0] && radialPosition - reach <= bounds[1] &&
                   axialPosition + reach >= bounds[2] && axialPosition - reach <= bounds[3];
        }
    } // namespace detail

    /// Returns whether the mobile master owns this sphere-sphere or level-set pair.
    /// Use physical radii and original particle indices to preserve ownership across grid reconfiguration.
    FUNDEM_MATH_HD constexpr bool isContactPairOwner(
        int masterIndex,
        int slaveIndex,
        Real masterRadius,
        Real slaveRadius,
        Real slaveInverseMass) noexcept
    {
        return slaveInverseMass == 0 || masterRadius < slaveRadius ||
               (masterRadius == slaveRadius && masterIndex < slaveIndex);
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

    /// Selects a candidate for a mobile level-set master. Physical radii determine ownership;
    /// the slave search radius encloses every region of its field that can contribute a contact.
    FUNDEM_MATH_HD constexpr bool isLevelSetParticleNeighbor(
        const Vec3& masterPosition,
        const Vec3& slavePosition,
        int masterIndex,
        int slaveIndex,
        Real masterRadius,
        Real slaveRadius,
        Real slaveSearchRadius,
        Real slaveInverseMass) noexcept
    {
        return isContactPairOwner(masterIndex, slaveIndex, masterRadius, slaveRadius, slaveInverseMass) &&
               hasBoundingSphereOverlap(masterPosition, slavePosition, masterRadius, slaveSearchRadius);
    }

    /// Tests whether the master surface-node sphere can reach the slave's finite interpolation grid.
    /// @param masterPosition World center of the master particle [m].
    /// @param slavePosition World center of the selected slave image [m].
    /// @param slaveOrientation Unit orientation from the slave frame to the world.
    /// @param gridOrigin First grid node in the slave frame [m].
    /// @param gridNodeCountsPerAxis Node counts along the grid axes.
    /// @param gridSpacing Distance between grid nodes [m].
    /// @param masterBoundingRadius Radius enclosing the master surface nodes [m].
    FUNDEM_MATH_HD inline bool overlapsLevelSetGridBounds(
        const Vec3& masterPosition,
        const Vec3& slavePosition,
        const Quaternion& slaveOrientation,
        const Vec3& gridOrigin,
        const FixedArray<int, 3>& gridNodeCountsPerAxis,
        Real gridSpacing,
        Real masterBoundingRadius) noexcept
    {
        const Vec3 slaveLocalMasterPosition = inverseRotateUnit(slaveOrientation, masterPosition - slavePosition);
        // Narrow-phase nodes are transformed and translated in world coordinates before entering the slave frame.
        const Real worldCoordinateScale =
            detail::abs(masterPosition.x) + detail::abs(masterPosition.y) + detail::abs(masterPosition.z)
            + detail::abs(slavePosition.x) + detail::abs(slavePosition.y) + detail::abs(slavePosition.z);
        const Real transformRoundoff = detail::k_gridBoundsTransformRoundoff * (worldCoordinateScale + masterBoundingRadius);
        // Both orientations satisfy the rigid-body unit-norm tolerance.
        const Real paddedRadius = masterBoundingRadius * (1 + 32 * k_defaultTolerance) + transformRoundoff;

        Real squaredDistanceToGrid = 0;
        for (int axis = 0; axis < 3; ++axis)
        {
            const Real lastGridNodeIndex = static_cast<Real>(gridNodeCountsPerAxis[axis] - 1);
            const Real lastGridNode = detail::fma(lastGridNodeIndex, gridSpacing, gridOrigin[axis]);
            const Real distanceOutsideGrid = detail::max(
                gridOrigin[axis] - slaveLocalMasterPosition[axis], slaveLocalMasterPosition[axis] - lastGridNode);
            const Real distanceToGrid = detail::max(0, distanceOutsideGrid);
            squaredDistanceToGrid += distanceToGrid * distanceToGrid;
        }
        return squaredDistanceToGrid <= paddedRadius * paddedRadius * (1 + detail::k_squaredRadiusRoundoff);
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
    /// @param[out] point Midpoint of the facing sphere surfaces in world coordinates [m].
    /// @param[out] normal Unit direction from the slave center to the master center.
    /// @param[out] overlap Penetration depth [m].
    /// @param[out] effectiveRadius Reduced sphere radius [m].
    FUNDEM_MATH_HD inline bool detectSphereSphereContact(
        Vec3& point,
        Vec3& normal,
        Real& overlap,
        Real& effectiveRadius,
        const Vec3& masterPosition,
        const Vec3& slavePosition,
        Real masterRadius,
        Real slaveRadius) noexcept
    {
        const Vec3 centerSeparation = masterPosition - slavePosition;
        const Real distanceSquaredBetweenCenters = normSquared(centerSeparation);
        const Real radiusSum = masterRadius + slaveRadius;
        const Real squaredRadiusSum = radiusSum * radiusSum;
        if (!hasSphereSphereContact(distanceSquaredBetweenCenters, squaredRadiusSum))
        {
            point = normal = Vec3::zero();
            overlap = effectiveRadius = 0;
            return false;
        }

        const Real centerDistance = detail::sqrt(distanceSquaredBetweenCenters);
        // The coincident-center branch above excludes a zero center distance.
        normal = centerSeparation / centerDistance;
        overlap = detail::max(Real{0}, radiusSum - centerDistance);
        point = slavePosition + (slaveRadius - 0.5 * overlap) * normal;
        // Sphere::isValid() requires both radii to be positive.
        effectiveRadius = masterRadius * slaveRadius / radiusSum;
        return true;
    }

    /// Finds the interpolation cell for a point in the level set's local frame.
    /// @param[out] cornerIndices Geometry-local sample indices in x-fastest order (000, 100, 010, ..., 111).
    /// @param[out] nodeOffset Signed offsets from the nearest nodes in grid spacings.
    /// A negative offset starts at the upper node. Zero belongs to the cell starting at the node.
    /// Returns false outside the half-open cell domain and leaves both outputs unchanged.
    FUNDEM_MATH_HD inline bool findLevelSetCell(
        int (&cornerIndices)[8],
        Vec3& nodeOffset,
        const Vec3& queryLocalPosition,
        const Vec3& gridOrigin,
        const FixedArray<int, 3>& gridNodeCountsPerAxis,
        Real gridSpacing,
        Real inverseGridSpacing) noexcept
    {
        const Vec3 gridPosition = (queryLocalPosition - gridOrigin) * inverseGridSpacing;
        int cell[3];
        Vec3 offset;
        for (int axis = 0; axis < 3; ++axis)
        {
            // Reject remote points before int conversion. An interior point can round to the last node.
            const int lastNode = gridNodeCountsPerAxis[axis] - 1;
            if (!(gridPosition[axis] >= 0 && gridPosition[axis] < gridNodeCountsPerAxis[axis]))
            {
                return false;
            }
            // Anchor midpoint ties at the lower node. Use the physical face even for inexact reciprocals.
            const int lowerNode = static_cast<int>(gridPosition[axis]);
            const int nearestNode = lowerNode + (gridPosition[axis] - lowerNode > 0.5 ? 1 : 0);
            const Real nodePosition = detail::fma(static_cast<Real>(nearestNode), gridSpacing, gridOrigin[axis]);
            offset[axis] = (queryLocalPosition[axis] - nodePosition) * inverseGridSpacing;
            const int cellIndex = offset[axis] < 0 ? nearestNode - 1 : nearestNode;
            if (cellIndex < 0 || cellIndex >= lastNode)
            {
                return false;
            }
            cell[axis] = cellIndex;
        }

        const int x = cell[0];
        const int y = cell[1];
        const int z = cell[2];
        nodeOffset = offset;
        // GeometryStorage::add checks that all samples for this shape fit in the int index range.
        const int rowStride = gridNodeCountsPerAxis[0];
        const int planeStride = rowStride * gridNodeCountsPerAxis[1];
        const int firstCorner = z * planeStride + y * rowStride + x;
        cornerIndices[0] = firstCorner;
        cornerIndices[1] = firstCorner + 1;
        cornerIndices[2] = firstCorner + rowStride;
        cornerIndices[3] = firstCorner + rowStride + 1;
        cornerIndices[4] = firstCorner + planeStride;
        cornerIndices[5] = firstCorner + planeStride + 1;
        cornerIndices[6] = firstCorner + planeStride + rowStride;
        cornerIndices[7] = firstCorner + planeStride + rowStride + 1;
        return true;
    }

    /// Locates the slave interpolation cell for a sphere center or surface node in world coordinates.
    /// Use a query radius of zero for a surface node.
    /// @param[out] cornerIndices Geometry-local sample indices in x-fastest order, unchanged on a miss.
    /// @param[out] nodeOffset Signed offsets from the nearest nodes in grid spacings, unchanged on a miss.
    /// @param sphereContactEnvelopeBounds Optional local intervals enclosing all eligible sphere-center cells [m].
    /// @param envelopeAxis Validated local envelope axis when bounds are supplied.
    FUNDEM_MATH_HD inline bool findLevelSetContactCell(
        int (&cornerIndices)[8],
        Vec3& nodeOffset,
        const Vec3& queryPosition,
        const Vec3& slavePosition,
        const Quaternion& slaveOrientation,
        const Vec3& gridOrigin,
        const FixedArray<int, 3>& gridNodeCountsPerAxis,
        Real gridSpacing,
        Real inverseGridSpacing,
        Real queryRadius,
        Real slaveSearchRadius,
        const FixedArray<Real, 4>* sphereContactEnvelopeBounds = nullptr,
        LevelSetVerletEnvelopeAxis envelopeAxis = LevelSetVerletEnvelopeAxis::None) noexcept
    {
        if (!hasBoundingSphereOverlap(queryPosition, slavePosition, queryRadius, slaveSearchRadius))
        {
            return false;
        }
        const Vec3 localPosition = inverseRotateUnit(slaveOrientation, queryPosition - slavePosition);
        if (sphereContactEnvelopeBounds != nullptr &&
            (*sphereContactEnvelopeBounds)[0] <= (*sphereContactEnvelopeBounds)[1] &&
            !detail::overlapsLocalLevelSetEnvelope(
                localPosition, queryPosition, slavePosition, *sphereContactEnvelopeBounds,
                envelopeAxis, slaveSearchRadius, 0))
        {
            return false;
        }
        return findLevelSetCell(
            cornerIndices, nodeOffset,
            localPosition, gridOrigin, gridNodeCountsPerAxis,
            gridSpacing, inverseGridSpacing);
    }

    namespace detail
    {
        /// Interpolates from the nearest endpoint using its signed offset in grid spacings.
        FUNDEM_MATH_HD constexpr Real interpolateDistance(Real lower, Real upper, Real nodeOffset) noexcept
        {
            // A tiny negative offset would disappear if converted to a fraction by adding one.
            const Real nearestValue = nodeOffset < 0 ? upper : lower;
            return nearestValue + nodeOffset * (upper - lower);
        }

        /// Samples the trilinear distance and differentiates the same interpolant for the outward world normal.
        /// @param[out] normal World surface normal, zero on a miss.
        /// @param[out] overlap Penetration depth, zero on a miss [m].
        FUNDEM_MATH_HD inline bool sampleLevelSetContact(
            Vec3& normal,
            Real& overlap,
            const Quaternion& levelSetOrientation,
            const Vec3& nodeOffset,
            const Real (&cornerDistances)[8],
            Real inverseGridSpacing,
            Real queryRadius) noexcept
        {
            const Real x = nodeOffset.x;
            const Real y = nodeOffset.y;
            const Real z = nodeOffset.z;
            // Interpolate along x on each of the four edges, then along y on the two z faces.
            const Real edge00 = interpolateDistance(cornerDistances[0], cornerDistances[1], x);
            const Real edge10 = interpolateDistance(cornerDistances[2], cornerDistances[3], x);
            const Real edge01 = interpolateDistance(cornerDistances[4], cornerDistances[5], x);
            const Real edge11 = interpolateDistance(cornerDistances[6], cornerDistances[7], x);
            const Real face0 = interpolateDistance(edge00, edge10, y);
            const Real face1 = interpolateDistance(edge01, edge11, y);
            overlap = queryRadius - interpolateDistance(face0, face1, z);
            if (overlap < 0)
            {
                normal = Vec3::zero();
                overlap = 0;
                return false;
            }

            const Real dx0 = interpolateDistance(
                cornerDistances[1] - cornerDistances[0], cornerDistances[3] - cornerDistances[2], y);
            const Real dx1 = interpolateDistance(
                cornerDistances[5] - cornerDistances[4], cornerDistances[7] - cornerDistances[6], y);
            const Vec3 localGradient = inverseGridSpacing * Vec3{
                interpolateDistance(dx0, dx1, z),
                interpolateDistance(edge10 - edge00, edge11 - edge01, z),
                face1 - face0};
            normal = rotateUnit(levelSetOrientation, localGradient);
            if (!tryNormalize(normal))
            {
                normal = Vec3::zero();
                overlap = 0;
                return false;
            }
            return true;
        }
    } // namespace detail

    /// Detects a sphere against the sampled slave level set and bisects the penetration segment.
    /// Supply the signed node offsets and eight distances [m] for the sphere center. A miss clears all outputs.
    /// @param[out] point World midpoint of the sphere–surface penetration segment [m].
    /// @param[out] normal Unit outward normal of the slave field in world coordinates.
    /// @param[out] overlap Sphere penetration depth [m].
    FUNDEM_MATH_HD inline bool detectSphereLevelSetContact(
        Vec3& point,
        Vec3& normal,
        Real& overlap,
        const Vec3& spherePosition,
        const Quaternion& levelSetOrientation,
        const Vec3& nodeOffset,
        const Real (&cornerDistances)[8],
        Real inverseGridSpacing,
        Real sphereRadius) noexcept
    {
        if (!detail::sampleLevelSetContact(
            normal, overlap,
            levelSetOrientation, nodeOffset, cornerDistances,
            inverseGridSpacing, sphereRadius))
        {
            point = Vec3::zero();
            return false;
        }
        point = spherePosition - (sphereRadius - 0.5 * overlap) * normal;
        return true;
    }

    /// Detects a master surface node against the sampled slave level set. The point bisects the penetration segment.
    /// Supply the signed node offsets and eight distances [m] for the surface node. A miss clears all outputs.
    /// @param[out] point World midpoint of the node penetration segment [m].
    /// @param[out] normal Unit outward normal of the slave field in world coordinates.
    /// @param[out] overlap Node penetration depth [m].
    FUNDEM_MATH_HD inline bool detectLevelSetNodeContact(
        Vec3& point,
        Vec3& normal,
        Real& overlap,
        const Vec3& nodePosition,
        const Quaternion& levelSetOrientation,
        const Vec3& nodeOffset,
        const Real (&cornerDistances)[8],
        Real inverseGridSpacing) noexcept
    {
        if (!detail::sampleLevelSetContact(
            normal, overlap,
            levelSetOrientation, nodeOffset, cornerDistances,
            inverseGridSpacing, 0))
        {
            point = Vec3::zero();
            return false;
        }
        point = nodePosition + (0.5 * overlap) * normal;
        return true;
    }
} // namespace fundem
