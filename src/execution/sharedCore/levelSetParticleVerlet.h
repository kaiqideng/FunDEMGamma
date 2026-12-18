/// @file levelSetParticleVerlet.h
#pragma once

#include "execution/sharedCore/contactDetection.h"
#include "geometry/types/LevelSetVerletEnvelope.h"

#include <limits>

namespace fundem
{
    namespace detail
    {
        // Only the buffered candidate search expands the interval at grid faces.
        inline constexpr Real k_gridFaceRoundoff = 4 * std::numeric_limits<Real>::epsilon();

        /// Returns the world direction of the selected local axis for a validated orientation.
        FUNDEM_MATH_HD inline Vec3 computeLevelSetVerletAxisDirection(
            const Quaternion& orientation,
            LevelSetVerletEnvelopeAxis envelopeAxis) noexcept
        {
            Vec3 localAxis{};
            localAxis[static_cast<int>(envelopeAxis)] = 1;
            const Vec3 imaginary{orientation.x, orientation.y, orientation.z};
            const Vec3 twiceCross = 2 * cross(imaginary, localAxis);
            // RigidBody::isValid() requires a unit orientation within tolerance, so its squared norm is positive.
            // Dividing by that norm makes the axis direction independent of tolerated quaternion scaling.
            return localAxis + (orientation.w * twiceCross + cross(imaginary, twiceCross)) / normSquared(orientation);
        }
    } // namespace detail

    /// Bounds motion of an enclosed point since the reference pose [m].
    /// @param position Current world-space position [m].
    /// @param referencePosition Reference world-space position [m].
    /// @param orientation Current unit local-to-world orientation.
    /// @param referenceOrientation Reference unit local-to-world orientation.
    /// @param boundingRadius Maximum distance of the point from the local origin [m].
    FUNDEM_MATH_HD inline Real computeLevelSetParticleVerletPointDisplacement(
        const Vec3& position,
        const Vec3& referencePosition,
        const Quaternion& orientation,
        const Quaternion& referenceOrientation,
        Real boundingRadius) noexcept
    {
        const Quaternion alignedReferenceOrientation = dot(orientation, referenceOrientation) < 0
            ? -referenceOrientation : referenceOrientation;
        // The unit quaternion chord is 2 sin(angle/4). Twice the radius times this chord bounds point motion.
        const Real rotationDistance = (2 * boundingRadius) * norm(orientation - alignedReferenceOrientation);
        const Real translationDistance = norm(position - referencePosition);
        if (translationDistance == 0 && rotationDistance == 0)
        {
            return 0;
        }

        // Account for world-space point arithmetic, including a translation that nearly cancels a local point.
        Real coordinateScale = boundingRadius;
        for (int axis = 0; axis < 3; ++axis)
        {
            coordinateScale = detail::max(
                coordinateScale, detail::max(detail::abs(position[axis]), detail::abs(referencePosition[axis])));
        }
        const Real transformRoundoff = detail::k_gridBoundsTransformRoundoff * coordinateScale;
        // The pose rotations used by contact search accept quaternions within the rigid-body unit-norm tolerance.
        const Real orientationRoundoff = rotationDistance > 0 ? (32 * k_defaultTolerance) * boundingRadius : 0;
        return translationDistance + rotationDistance + transformRoundoff + orientationRoundoff;
    }

    /// Bounds the motion of an axisymmetric envelope by its translation and directed axis tilt [m].
    /// @param position Current world-space center [m].
    /// @param referencePosition Cached world-space center [m].
    /// @param orientation Current local-to-world orientation.
    /// @param referenceOrientation Cached local-to-world orientation.
    /// @param envelopeAxis Validated axis of the envelope in the slave frame.
    /// @param boundingRadius Maximum distance of envelope points from the local origin [m].
    FUNDEM_MATH_HD inline Real computeLevelSetParticleVerletEnvelopeDisplacement(
        const Vec3& position,
        const Vec3& referencePosition,
        const Quaternion& orientation,
        const Quaternion& referenceOrientation,
        LevelSetVerletEnvelopeAxis envelopeAxis,
        Real boundingRadius) noexcept
    {
        const Real translationDistance = norm(position - referencePosition);
        if (orientation == referenceOrientation)
        {
            return translationDistance;
        }

        const Vec3 axis = detail::computeLevelSetVerletAxisDirection(orientation, envelopeAxis);
        const Vec3 referenceAxis = detail::computeLevelSetVerletAxisDirection(referenceOrientation, envelopeAxis);
        const Real axisChord = norm(axis - referenceAxis);
        // A minimum tilt maps the axes. The remaining rotation is a spin, which preserves the envelope.
        return translationDistance + boundingRadius * axisChord;
    }

    /// Tests a spherical query against the closed, expanded radial and axial intervals of an envelope.
    /// @param queryPosition World-space center of the master bound or master surface node [m].
    /// @param slavePosition World-space center of the selected slave image [m].
    /// @param slaveOrientation Slave local-to-world orientation.
    /// @param bounds Local radial minimum and maximum, followed by axial minimum and maximum [m].
    /// @param envelopeAxis Validated axis of the envelope in the slave frame.
    /// @param boundingRadius Maximum distance of envelope points from the local origin [m].
    /// @param queryRadius Master bounding radius plus particle skin, or the surface-node skin [m].
    FUNDEM_MATH_HD inline bool overlapsLevelSetVerletEnvelope(
        const Vec3& queryPosition,
        const Vec3& slavePosition,
        const Quaternion& slaveOrientation,
        const FixedArray<Real, 4>& bounds,
        LevelSetVerletEnvelopeAxis envelopeAxis,
        Real boundingRadius,
        Real queryRadius) noexcept
    {
        const Vec3 localPosition = inverseRotateUnit(slaveOrientation, queryPosition - slavePosition);
        return detail::overlapsLocalLevelSetEnvelope(
            localPosition, queryPosition, slavePosition, bounds, envelopeAxis, boundingRadius, queryRadius);
    }

    /// Locates the inclusive grid cells reached by a closed, buffered surface-node query.
    /// @param[out] lowerCell First cell along each axis on an overlap.
    /// @param[out] upperCell Last cell along each axis on an overlap.
    /// @param nodeWorldPosition World-space master surface node at rebuild [m].
    /// @param slavePosition World-space center of the selected slave image [m].
    /// @param slaveOrientation Slave local-to-world orientation.
    /// @param gridOrigin First slave grid node in the local frame [m].
    /// @param gridNodeCountsPerAxis Number of grid nodes along each axis.
    /// @param gridSpacing Distance between adjacent grid nodes [m].
    /// @param inverseGridSpacing Reciprocal of grid spacing [1/m].
    /// @param skin Node neighbor buffer [m].
    /// @return True if the expanded query intersects the grid. Outputs remain unchanged on a miss.
    FUNDEM_MATH_HD inline bool computeLevelSetParticleContactCellBounds(
        FixedArray<int, 3>& lowerCell,
        FixedArray<int, 3>& upperCell,
        const Vec3& nodeWorldPosition,
        const Vec3& slavePosition,
        const Quaternion& slaveOrientation,
        const Vec3& gridOrigin,
        const FixedArray<int, 3>& gridNodeCountsPerAxis,
        Real gridSpacing,
        Real inverseGridSpacing,
        Real skin) noexcept
    {
        const Vec3 nodeLocalPosition = inverseRotateUnit(slaveOrientation, nodeWorldPosition - slavePosition);
        const Real transformRoundoff =
            detail::k_gridBoundsTransformRoundoff * detail::abs(nodeWorldPosition.x)
            + detail::k_gridBoundsTransformRoundoff * detail::abs(nodeWorldPosition.y)
            + detail::k_gridBoundsTransformRoundoff * detail::abs(nodeWorldPosition.z)
            + detail::k_gridBoundsTransformRoundoff * detail::abs(slavePosition.x)
            + detail::k_gridBoundsTransformRoundoff * detail::abs(slavePosition.y)
            + detail::k_gridBoundsTransformRoundoff * detail::abs(slavePosition.z);

        FixedArray<int, 3> clippedLowerCell{};
        FixedArray<int, 3> clippedUpperCell{};
        for (int axis = 0; axis < 3; ++axis)
        {
            const int lastCell = gridNodeCountsPerAxis[axis] - 2;
            const Real lastNode = detail::fma(static_cast<Real>(lastCell + 1), gridSpacing, gridOrigin[axis]);
            const Real faceRoundoff = detail::k_gridFaceRoundoff *
                detail::max(detail::abs(gridOrigin[axis]), detail::abs(lastNode));
            const Real reach = skin + transformRoundoff + faceRoundoff;
            const Real queryLower = nodeLocalPosition[axis] - reach;
            const Real queryUpper = nodeLocalPosition[axis] + reach;
            if (queryUpper < gridOrigin[axis] || queryLower > lastNode)
            {
                return false;
            }

            // Expand normalized endpoints too, so a face touched by the closed box retains the adjoining cells.
            const Real indexRoundoff = detail::k_gridFaceRoundoff * (lastCell + 1);
            const Real lowerGridPosition = (queryLower - gridOrigin[axis]) * inverseGridSpacing - indexRoundoff;
            const Real upperGridPosition = (queryUpper - gridOrigin[axis]) * inverseGridSpacing + indexRoundoff;
            clippedLowerCell[axis] = lowerGridPosition < lastCell
                ? static_cast<int>(detail::max(0, lowerGridPosition)) : lastCell;
            clippedUpperCell[axis] = upperGridPosition < lastCell
                ? static_cast<int>(detail::max(0, upperGridPosition)) : lastCell;
        }
        lowerCell = clippedLowerCell;
        upperCell = clippedUpperCell;
        return true;
    }

} // namespace fundem
