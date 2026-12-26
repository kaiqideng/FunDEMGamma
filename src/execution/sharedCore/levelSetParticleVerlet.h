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
        inline constexpr Real k_sdfGridFaceRoundoff = 4 * std::numeric_limits<Real>::epsilon();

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

    /// Merges displacement bounds for two disjoint groups of level-set particles [m].
    /// Each pair bound excludes self pairs. A cross-group pair always uses distinct particles.
    /// Use negative infinity for a group with no eligible master or slave.
    FUNDEM_MATH_HD constexpr Real mergeLevelSetPairDisplacementBounds(
        Real firstMaster,
        Real firstSlave,
        Real firstPair,
        Real secondMaster,
        Real secondSlave,
        Real secondPair) noexcept
    {
        const Real withinGroupBound = detail::max(firstPair, secondPair);
        const Real crossGroupBound = detail::max(firstMaster + secondSlave, secondMaster + firstSlave);
        return detail::max(withinGroupBound, crossGroupBound);
    }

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
        const Real transformRoundoff = detail::k_levelSetTransformRoundoff * coordinateScale;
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
    /// @param queryWorldPosition World-space center of the master bound or master surface node [m].
    /// @param slavePosition World-space center of the selected slave image [m].
    /// @param slaveOrientation Slave local-to-world orientation.
    /// @param envelopeBounds Local radial minimum and maximum, followed by axial minimum and maximum [m].
    /// @param envelopeAxis Validated axis of the envelope in the slave frame.
    /// @param envelopeBoundingRadius Maximum distance of envelope points from the local origin [m].
    /// @param queryRadius Master bounding radius plus particle skin, or the surface-node skin [m].
    FUNDEM_MATH_HD inline bool overlapsLevelSetVerletEnvelope(
        const Vec3& queryWorldPosition,
        const Vec3& slavePosition,
        const Quaternion& slaveOrientation,
        const FixedArray<Real, 4>& envelopeBounds,
        LevelSetVerletEnvelopeAxis envelopeAxis,
        Real envelopeBoundingRadius,
        Real queryRadius) noexcept
    {
        const Vec3 queryLocalPosition = inverseRotateUnit(slaveOrientation, queryWorldPosition - slavePosition);
        return detail::overlapsLocalLevelSetEnvelope(queryLocalPosition,
                                                     queryWorldPosition,
                                                     slavePosition,
                                                     envelopeBounds,
                                                     envelopeAxis,
                                                     envelopeBoundingRadius,
                                                     queryRadius);
    }

    /// Locates the inclusive SDF cells reached by a closed, buffered surface-node query.
    /// @param[out] minimumSdfCellCoordinates First SDF cell along each axis on an overlap.
    /// @param[out] maximumSdfCellCoordinates Last SDF cell along each axis on an overlap.
    /// @param surfaceNodeWorldPosition World-space master surface node at rebuild [m].
    /// @param slavePosition World-space center of the selected slave image [m].
    /// @param slaveOrientation Slave local-to-world orientation.
    /// @param sdfGridOrigin First slave SDF grid node in the local frame [m].
    /// @param sdfGridNodeCountsPerAxis Number of SDF grid nodes along each axis.
    /// @param sdfGridSpacing Distance between adjacent SDF grid nodes [m].
    /// @param inverseSdfGridSpacing Reciprocal of grid spacing [1/m].
    /// @param surfaceNodeVerletSkin Node neighbor buffer [m].
    /// @return True if the expanded query intersects the grid. Outputs remain unchanged on a miss.
    FUNDEM_MATH_HD inline bool computeBufferedSdfCellBounds(
        FixedArray<int, 3>& minimumSdfCellCoordinates,
        FixedArray<int, 3>& maximumSdfCellCoordinates,
        const Vec3& surfaceNodeWorldPosition,
        const Vec3& slavePosition,
        const Quaternion& slaveOrientation,
        const Vec3& sdfGridOrigin,
        const FixedArray<int, 3>& sdfGridNodeCountsPerAxis,
        Real sdfGridSpacing,
        Real inverseSdfGridSpacing,
        Real surfaceNodeVerletSkin) noexcept
    {
        const Vec3 surfaceNodeInSlaveFrame =
            inverseRotateUnit(slaveOrientation, surfaceNodeWorldPosition - slavePosition);
        const Real transformRoundoff =
            detail::k_levelSetTransformRoundoff * detail::abs(surfaceNodeWorldPosition.x)
            + detail::k_levelSetTransformRoundoff * detail::abs(surfaceNodeWorldPosition.y)
            + detail::k_levelSetTransformRoundoff * detail::abs(surfaceNodeWorldPosition.z)
            + detail::k_levelSetTransformRoundoff * detail::abs(slavePosition.x)
            + detail::k_levelSetTransformRoundoff * detail::abs(slavePosition.y)
            + detail::k_levelSetTransformRoundoff * detail::abs(slavePosition.z);

        FixedArray<int, 3> clippedMinimumSdfCell{};
        FixedArray<int, 3> clippedMaximumSdfCell{};
        for (int axis = 0; axis < 3; ++axis)
        {
            const int lastSdfCellIndex = sdfGridNodeCountsPerAxis[axis] - 2;
            const Real lastSdfNodeCoordinate =
                detail::fma(static_cast<Real>(lastSdfCellIndex + 1), sdfGridSpacing, sdfGridOrigin[axis]);
            const Real sdfFaceRoundoff = detail::k_sdfGridFaceRoundoff *
                detail::max(detail::abs(sdfGridOrigin[axis]), detail::abs(lastSdfNodeCoordinate));
            const Real expandedNodeSearchRadius = surfaceNodeVerletSkin + transformRoundoff + sdfFaceRoundoff;
            const Real minimumQueryCoordinate = surfaceNodeInSlaveFrame[axis] - expandedNodeSearchRadius;
            const Real maximumQueryCoordinate = surfaceNodeInSlaveFrame[axis] + expandedNodeSearchRadius;
            if (maximumQueryCoordinate < sdfGridOrigin[axis] || minimumQueryCoordinate > lastSdfNodeCoordinate)
            {
                return false;
            }

            // Expand normalized endpoints too, so a face touched by the closed box retains the adjoining cells.
            const Real sdfIndexRoundoff = detail::k_sdfGridFaceRoundoff * (lastSdfCellIndex + 1);
            const Real minimumSdfGridCoordinate =
                (minimumQueryCoordinate - sdfGridOrigin[axis]) * inverseSdfGridSpacing - sdfIndexRoundoff;
            const Real maximumSdfGridCoordinate =
                (maximumQueryCoordinate - sdfGridOrigin[axis]) * inverseSdfGridSpacing + sdfIndexRoundoff;
            clippedMinimumSdfCell[axis] = minimumSdfGridCoordinate < lastSdfCellIndex
                ? static_cast<int>(detail::max(0, minimumSdfGridCoordinate)) : lastSdfCellIndex;
            clippedMaximumSdfCell[axis] = maximumSdfGridCoordinate < lastSdfCellIndex
                ? static_cast<int>(detail::max(0, maximumSdfGridCoordinate)) : lastSdfCellIndex;
        }
        minimumSdfCellCoordinates = clippedMinimumSdfCell;
        maximumSdfCellCoordinates = clippedMaximumSdfCell;
        return true;
    }

    /// Tests whether a buffered surface node reaches any potentially active cell in the slave SDF.
    /// @param surfaceNodeWorldPosition World-space master surface node at rebuild [m].
    /// @param slavePosition World-space center of the selected slave image [m].
    /// @param slaveOrientation Slave local-to-world orientation.
    /// @param sdfGridOrigin First slave SDF grid node in the local frame [m].
    /// @param sdfGridNodeCountsPerAxis Node counts used as strides for lower-corner indexing.
    /// @param sdfGridSpacing Distance between adjacent SDF grid nodes [m].
    /// @param inverseSdfGridSpacing Reciprocal of grid spacing [1/m].
    /// @param surfaceNodeVerletSkin Node neighbor buffer [m].
    /// @param sdfCellContactFlags Flags starting at this geometry's first signed-distance sample.
    FUNDEM_MATH_HD inline bool hasPotentialContactInSdfCells(
        const Vec3& surfaceNodeWorldPosition,
        const Vec3& slavePosition,
        const Quaternion& slaveOrientation,
        const Vec3& sdfGridOrigin,
        const FixedArray<int, 3>& sdfGridNodeCountsPerAxis,
        Real sdfGridSpacing,
        Real inverseSdfGridSpacing,
        Real surfaceNodeVerletSkin,
        const unsigned char* sdfCellContactFlags) noexcept
    {
        FixedArray<int, 3> minimumSdfCellCoordinates{}, maximumSdfCellCoordinates{};
        if (!computeBufferedSdfCellBounds(
                minimumSdfCellCoordinates, maximumSdfCellCoordinates,
                surfaceNodeWorldPosition, slavePosition, slaveOrientation,
                sdfGridOrigin, sdfGridNodeCountsPerAxis, sdfGridSpacing, inverseSdfGridSpacing, surfaceNodeVerletSkin))
        {
            return false;
        }

        const int sdfRowStride = sdfGridNodeCountsPerAxis[0];
        const int sdfPlaneStride = sdfRowStride * sdfGridNodeCountsPerAxis[1];
        for (int sdfCellZ = minimumSdfCellCoordinates[2]; sdfCellZ <= maximumSdfCellCoordinates[2]; ++sdfCellZ)
        {
            for (int sdfCellY = minimumSdfCellCoordinates[1]; sdfCellY <= maximumSdfCellCoordinates[1]; ++sdfCellY)
            {
                const int sdfRowOffset = sdfCellZ * sdfPlaneStride + sdfCellY * sdfRowStride;
                for (int sdfCellX = minimumSdfCellCoordinates[0]; sdfCellX <= maximumSdfCellCoordinates[0]; ++sdfCellX)
                {
                    if (sdfCellContactFlags[sdfRowOffset + sdfCellX] != 0)
                    {
                        return true;
                    }
                }
            }
        }
        return false;
    }
} // namespace fundem
