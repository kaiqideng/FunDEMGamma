/// @file periodicGridSearch.h
#pragma once

#include "math/Indexing.h"
#include "math/Vec3.h"
#include "math/FixedArray.h"

namespace fundem
{
    /// Bounds the extra rounding introduced by translating a query in world coordinates.
    FUNDEM_MATH_HD constexpr Real periodicQueryRoundoff(
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real maximumPairSearchRadius) noexcept
    {
        Real coordinateScale = maximumPairSearchRadius;
        for (int axis = 0; axis < 3; ++axis)
        {
            if (periodicAxes[axis])
            {
                const Real lowerMagnitude = detail::abs(minimumBoundary[axis]);
                const Real upperMagnitude = detail::abs(minimumBoundary[axis] + domainLength[axis]);
                coordinateScale = coordinateScale < lowerMagnitude ? lowerMagnitude : coordinateScale;
                coordinateScale = coordinateScale < upperMagnitude ? upperMagnitude : coordinateScale;
                coordinateScale = coordinateScale < domainLength[axis] ? domainLength[axis] : coordinateScale;
            }
        }
        return detail::k_spatialGridSearchRoundoff * coordinateScale;
    }

    /// Finds the inclusive slave image indices whose queries can touch the periodic seams.
    /// An index of -1 means the slave shifts by -L and the folded query shifts by +L.
    /// Returns the same roundoff allowance for the translated queries [m].
    FUNDEM_MATH_HD inline Real computePeriodicQueryImageBounds(
        FixedArray<int, 3>& minimumSlaveImageIndex,
        FixedArray<int, 3>& maximumSlaveImageIndex,
        const Vec3& foldedMasterPosition,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real maximumPairSearchRadius) noexcept
    {
        const Real periodicImageRoundoff =
            periodicQueryRoundoff(minimumBoundary, domainLength, periodicAxes, maximumPairSearchRadius);
        const Real expandedSearchRadius = maximumPairSearchRadius + periodicImageRoundoff;
        for (int axis = 0; axis < 3; ++axis)
        {
            const Real distanceFromMinimum = foldedMasterPosition[axis] - minimumBoundary[axis];
            minimumSlaveImageIndex[axis] = periodicAxes[axis] && distanceFromMinimum <= expandedSearchRadius ? -1 : 0;
            maximumSlaveImageIndex[axis] =
                periodicAxes[axis] && domainLength[axis] - distanceFromMinimum <= expandedSearchRadius ? 1 : 0;
        }
        return periodicImageRoundoff;
    }

    /// Translates the folded master in the direction opposite to the selected slave image [m].
    FUNDEM_MATH_HD inline Vec3 computePeriodicSpatialQueryPosition(
        const Vec3& foldedMasterPosition,
        const Vec3& domainLength,
        const FixedArray<int, 3>& slaveImageIndex) noexcept
    {
        Vec3 spatialQueryPosition = foldedMasterPosition;
        for (int axis = 0; axis < 3; ++axis)
        {
            if (slaveImageIndex[axis] != 0)
            {
                spatialQueryPosition[axis] -= slaveImageIndex[axis] * domainLength[axis];
            }
        }
        return spatialQueryPosition;
    }

    /// Returns the query center and expands the search radius only for a translated image.
    /// @param[out] spatialQueryRadius Broad-phase master radius for the selected image [m].
    FUNDEM_MATH_HD inline Vec3 computePeriodicSpatialQuery(
        Real& spatialQueryRadius,
        const Vec3& foldedMasterPosition,
        const Vec3& domainLength,
        const FixedArray<int, 3>& slaveImageIndex,
        Real masterSearchRadius,
        Real imageRoundoff) noexcept
    {
        const bool isPrimaryImage = slaveImageIndex == FixedArray<int, 3>{};
        spatialQueryRadius = isPrimaryImage ? masterSearchRadius : masterSearchRadius + imageRoundoff;
        return computePeriodicSpatialQueryPosition(foldedMasterPosition, domainLength, slaveImageIndex);
    }
} // namespace fundem
