/// @file periodicBoundary.h
#pragma once

#include "math/Constants.h"
#include "math/FixedArray.h"
#include "math/Vec3.h"

#include <cmath>
#include <cstddef>

namespace fundem
{
    /// Returns whether any axis in the configured domain is periodic.
    FUNDEM_MATH_HD constexpr bool hasPeriodicAxes(const FixedArray<bool, 3>& periodicAxes) noexcept
    {
        return periodicAxes[0] || periodicAxes[1] || periodicAxes[2];
    }

    /// Folds enabled coordinates into the half-open primary domain for grid queries.
    /// DEMSolver initialization guarantees a positive length for each enabled axis.
    FUNDEM_MATH_HD inline Vec3 wrapPeriodicPosition(
        const Vec3& position,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes) noexcept
    {
        Vec3 wrappedPosition = position;
        for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
        {
            if (!periodicAxes[axis])
            {
                continue;
            }
            const Real offsetFromDomainMinimum = position[axis] - minimumBoundary[axis];
            const Real periodLength = domainLength[axis];
            if (offsetFromDomainMinimum >= 0 && offsetFromDomainMinimum < periodLength)
            {
                continue;
            }
            // The period is positive on this axis.
            Real wrappedDomainOffset = ::fmod(offsetFromDomainMinimum, periodLength);
            if (wrappedDomainOffset < 0)
            {
                wrappedDomainOffset += periodLength;
            }
            wrappedPosition[axis] = minimumBoundary[axis] + wrappedDomainOffset;
            // Adding the lower bound can round a point just inside the box to its upper face.
            if (wrappedPosition[axis] - minimumBoundary[axis] >= periodLength)
            {
                wrappedPosition[axis] = minimumBoundary[axis];
            }
        }
        return wrappedPosition;
    }

    /// Chooses the nearest slave image in the master's continuous coordinate frame.
    /// Reuses a previously folded master for every candidate in this search.
    /// The output image index records shifts of the wrapped slave by -1, 0 or 1 period per axis.
    FUNDEM_MATH_HD inline Vec3 computePeriodicSlavePosition(
        FixedArray<int, 3>& slaveImageIndex,
        const Vec3& masterPosition,
        const Vec3& foldedMasterPosition,
        const Vec3& slavePosition,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes) noexcept
    {
        slaveImageIndex = {};
        const Vec3 wrappedSlave = wrapPeriodicPosition(slavePosition, minimumBoundary, domainLength, periodicAxes);
        Vec3 slaveImagePosition = slavePosition;
        for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
        {
            if (!periodicAxes[axis])
            {
                continue;
            }
            const Real periodLength = domainLength[axis];
            const Real halfPeriod = 0.5 * periodLength;
            const Real wrappedSeparation = wrappedSlave[axis] - foldedMasterPosition[axis];
            if (wrappedSeparation > halfPeriod)
            {
                slaveImageIndex[axis] = -1;
            }
            else if (wrappedSeparation < -halfPeriod)
            {
                slaveImageIndex[axis] = 1;
            }
            const Real unwrappedSeparation = slavePosition[axis] - masterPosition[axis];
            if (unwrappedSeparation > halfPeriod || unwrappedSeparation < -halfPeriod)
            {
                slaveImagePosition[axis] =
                    masterPosition[axis] + (wrappedSeparation + slaveImageIndex[axis] * periodLength);
            }
        }
        return slaveImagePosition;
    }

    /// Chooses the nearest slave image in the master's continuous coordinate frame.
    /// The output image index records shifts of the wrapped slave by -1, 0 or 1 period per axis.
    FUNDEM_MATH_HD inline Vec3 computePeriodicSlavePosition(
        FixedArray<int, 3>& slaveImageIndex,
        const Vec3& masterPosition,
        const Vec3& slavePosition,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes) noexcept
    {
        if (!hasPeriodicAxes(periodicAxes))
        {
            slaveImageIndex = {};
            return slavePosition;
        }
        const Vec3 foldedMasterPosition =
            wrapPeriodicPosition(masterPosition, minimumBoundary, domainLength, periodicAxes);
        return computePeriodicSlavePosition(
            slaveImageIndex, masterPosition, foldedMasterPosition, slavePosition,
            minimumBoundary, domainLength, periodicAxes);
    }

    /// Returns the slave center used for relative contact velocity and both torque arms.
    FUNDEM_MATH_HD inline Vec3 computePeriodicSlavePosition(
        const Vec3& masterPosition,
        const Vec3& slavePosition,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes) noexcept
    {
        FixedArray<int, 3> slaveImageIndex;
        return computePeriodicSlavePosition(
            slaveImageIndex, masterPosition, slavePosition, minimumBoundary, domainLength, periodicAxes);
    }
} // namespace fundem
