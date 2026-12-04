/// @file periodicGridSearch.h
#pragma once

#include "math/Indexing.h"
#include "math/Vec3.h"

#include <cuda/std/array>

namespace fundem
{
    /// Bounds the extra rounding introduced by translating a query in world coordinates.
    FUNDEM_MATH_HD constexpr Real periodicQueryRoundoff(
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real reach) noexcept
    {
        Real coordinateScale = reach;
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
        return detail::k_gridSearchRoundoff * coordinateScale;
    }

    /// Finds the inclusive slave image indices whose queries can touch the periodic seams.
    /// An index of -1 means the slave shifts by -L and the folded query shifts by +L.
    FUNDEM_MATH_HD inline void computePeriodicQueryImageBounds(
        cuda::std::array<int, 3>& minimumSlaveImageIndex,
        cuda::std::array<int, 3>& maximumSlaveImageIndex,
        const Vec3& foldedMasterPosition,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real reach) noexcept
    {
        const Real expandedReach = reach + periodicQueryRoundoff(minimumBoundary, domainLength, periodicAxes, reach);
        for (int axis = 0; axis < 3; ++axis)
        {
            const Real distanceFromMinimum = foldedMasterPosition[axis] - minimumBoundary[axis];
            minimumSlaveImageIndex[axis] = periodicAxes[axis] && distanceFromMinimum <= expandedReach ? -1 : 0;
            maximumSlaveImageIndex[axis] =
                periodicAxes[axis] && domainLength[axis] - distanceFromMinimum <= expandedReach ? 1 : 0;
        }
    }
} // namespace fundem
