/// @file ContactDissipation.h
#pragma once

#include "math/Constants.h"

#include <cmath>
#include <limits>

namespace fundem::detail
{
    /// Converts normal restitution to the dimensionless damping ratio of a linear spring-dashpot contact.
    /// @param restitutionCoefficient Normal coefficient of restitution in [0, 1].
    /// @return Damping ratio, or NaN for a coefficient outside the interval.
    inline Real computeDissipationFromRestitution(Real restitutionCoefficient) noexcept
    {
        if (!(restitutionCoefficient >= 0 && restitutionCoefficient <= 1))
        {
            return std::numeric_limits<Real>::quiet_NaN();
        }
        if (restitutionCoefficient == 0)
        {
            return 1;
        }
        if (restitutionCoefficient == 1)
        {
            return 0;
        }
        const Real negativeLogRestitution = -std::log(restitutionCoefficient);
        // The square root is at least pi for every restitution in (0, 1).
        return negativeLogRestitution / std::sqrt(k_pi * k_pi + negativeLogRestitution * negativeLogRestitution);
    }
} // namespace fundem::detail
