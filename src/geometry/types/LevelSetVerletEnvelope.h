/// @file LevelSetVerletEnvelope.h
#pragma once

#include "math/Constants.h"
#include "math/FixedArray.h"

#include <limits>

namespace fundem
{
    /// A geometry-local axis through the shape origin used for the swept search envelope.
    enum class LevelSetVerletEnvelopeAxis : int
    {
        None = -1,
        X = 0,
        Y = 1,
        Z = 2
    };

    /// Checks whether the axis is disabled or identifies a Cartesian direction.
    constexpr bool isValidLevelSetVerletEnvelopeAxis(LevelSetVerletEnvelopeAxis axis) noexcept
    {
        return axis >= LevelSetVerletEnvelopeAxis::None && axis <= LevelSetVerletEnvelopeAxis::Z;
    }

    /// An empty radial interval indicates that no swept search bounds are available.
    inline constexpr FixedArray<Real, 4> k_emptyLevelSetVerletEnvelopeBounds{0, -1, 0, 0};

    namespace detail
    {
        inline constexpr Real k_trilinearRoundoff = 12 * std::numeric_limits<Real>::epsilon();
        inline constexpr Real k_sdfCellInterpolationRoundoff = 16 * std::numeric_limits<Real>::epsilon();
    } // namespace detail

    /// Checks whether a trilinear SDF cell can contain a point at the contact threshold or below.
    /// @param sdfCellCornerDistances Eight finite SDF samples [m].
    /// @param contactThreshold Maximum distance for a possible contact. Zero for a surface node [m].
    FUNDEM_MATH_HD inline bool canSdfCellContainContact(
        const Real (&sdfCellCornerDistances)[8], Real contactThreshold = 0) noexcept
    {
        Real minimumSignedDistance = sdfCellCornerDistances[0];
        Real maximumDistanceMagnitude = detail::abs(minimumSignedDistance);
        for (int sdfCornerIndex = 1; sdfCornerIndex < 8; ++sdfCornerIndex)
        {
            minimumSignedDistance = sdfCellCornerDistances[sdfCornerIndex] < minimumSignedDistance
                                        ? sdfCellCornerDistances[sdfCornerIndex]
                                        : minimumSignedDistance;
            maximumDistanceMagnitude =
                detail::max(maximumDistanceMagnitude, detail::abs(sdfCellCornerDistances[sdfCornerIndex]));
        }
        // Pad only the candidate cell bound. Contact detection uses the unadjusted interpolated distance.
        const Real sdfInterpolationRoundoff = (detail::k_trilinearRoundoff + detail::k_sdfCellInterpolationRoundoff) *
            (contactThreshold + maximumDistanceMagnitude);
        return minimumSignedDistance <= contactThreshold + sdfInterpolationRoundoff;
    }
} // namespace fundem
