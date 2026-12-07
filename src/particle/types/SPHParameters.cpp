/// @file SPHParameters.cpp
#include "particle/types/SPHParameters.h"

#include "math/Vec3.h"

namespace fundem
{
    bool SPHParameters::isValid() const noexcept
    {
        const Real mass = particleMass();
        const Real kernelRadius = supportRadius();
        const Real impedance = referenceDensity * soundSpeed;
        // Short-circuit evaluation checks each reciprocal's divisor before the division.
        return isFinite(spacing) && spacing > 0 && isFinite(smoothingLength) && smoothingLength > 0 &&
               isFinite(kernelRadius * kernelRadius) && isFinite(referenceDensity) && referenceDensity > 0 &&
               isFinite(soundSpeed) && soundSpeed > 0 && isFinite(soundSpeed * soundSpeed) &&
               isFinite(1 / soundSpeed) && isFinite(dynamicViscosity) && dynamicViscosity >= 0 && isFinite(mass) &&
               mass > 0 && isFinite(1 / mass) && isFinite(impedance) && impedance > 0 && isFinite(1 / impedance);
    }
} // namespace fundem
