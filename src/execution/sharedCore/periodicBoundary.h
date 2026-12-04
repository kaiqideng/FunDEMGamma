/// @file periodicBoundary.h
#pragma once

#include "math/Constants.h"
#include "math/Vec3.h"

#include <cuda/std/array>

#include <cmath>
#include <cstddef>

namespace fundem
{
    /// Returns whether any axis in the configured domain is periodic.
    FUNDEM_MATH_HD constexpr bool hasPeriodicAxes(const cuda::std::array<bool, 3>& periodicAxes) noexcept
    {
        return periodicAxes[0] || periodicAxes[1] || periodicAxes[2];
    }

    /// Folds enabled coordinates into the half-open primary domain for grid queries.
    /// Solver initialization guarantees a positive length for each enabled axis.
    FUNDEM_MATH_HD inline Vec3 wrapPeriodicPosition(
        const Vec3& position,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes) noexcept
    {
        Vec3 wrappedPosition = position;
        for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
        {
            if (!periodicAxes[axis])
            {
                continue;
            }
            const Real offset = position[axis] - minimumBoundary[axis];
            const Real length = domainLength[axis];
            if (offset >= 0 && offset < length)
            {
                continue;
            }
            // The period is positive on this axis.
            Real wrappedOffset = ::fmod(offset, length);
            if (wrappedOffset < 0)
            {
                wrappedOffset += length;
            }
            wrappedPosition[axis] = minimumBoundary[axis] + wrappedOffset;
            // Adding the lower bound can round a point just inside the box to its upper face.
            if (wrappedPosition[axis] - minimumBoundary[axis] >= length)
            {
                wrappedPosition[axis] = minimumBoundary[axis];
            }
        }
        return wrappedPosition;
    }

    /// Chooses the nearest slave image in the master's continuous coordinate frame.
    /// The output image index records shifts of the wrapped slave by -1, 0 or 1 period per axis.
    FUNDEM_MATH_HD inline Vec3 computePeriodicSlavePosition(
        cuda::std::array<int, 3>& slaveImageIndex,
        const Vec3& masterPosition,
        const Vec3& slavePosition,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes) noexcept
    {
        slaveImageIndex = {};
        if (!hasPeriodicAxes(periodicAxes))
        {
            return slavePosition;
        }
        const Vec3 wrappedMaster = wrapPeriodicPosition(masterPosition, minimumBoundary, domainLength, periodicAxes);
        const Vec3 wrappedSlave = wrapPeriodicPosition(slavePosition, minimumBoundary, domainLength, periodicAxes);
        Vec3 slaveImagePosition = slavePosition;
        for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
        {
            if (!periodicAxes[axis])
            {
                continue;
            }
            const Real length = domainLength[axis];
            const Real halfLength = 0.5 * length;
            const Real wrappedSeparation = wrappedSlave[axis] - wrappedMaster[axis];
            if (wrappedSeparation > halfLength)
            {
                slaveImageIndex[axis] = -1;
            }
            else if (wrappedSeparation < -halfLength)
            {
                slaveImageIndex[axis] = 1;
            }
            const Real separation = slavePosition[axis] - masterPosition[axis];
            if (separation > halfLength || separation < -halfLength)
            {
                slaveImagePosition[axis] =
                    masterPosition[axis] + (wrappedSeparation + slaveImageIndex[axis] * length);
            }
        }
        return slaveImagePosition;
    }
} // namespace fundem
