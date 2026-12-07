/// @file SPHParameters.h
#pragma once

#include "math/Vec3.h"

namespace fundem
{
    /// Reference discretization and material values for one weakly compressible fluid particle.
    class SPHParameters
    {
    public:
        Real spacing{0};             ///< Initial center spacing [m].
        Real smoothingLength{0};     ///< Wendland kernel scale [m].
        Real referenceDensity{1000}; ///< Density at zero gauge pressure [kg/m³].
        Real soundSpeed{10};         ///< Numerical acoustic speed [m/s].
        Real dynamicViscosity{0};    ///< Newtonian dynamic viscosity [Pa s].

        constexpr Real supportRadius() const noexcept { return 2 * smoothingLength; }

        constexpr Real referenceVolume() const noexcept { return spacing * spacing * spacing; }

        constexpr Real particleMass() const noexcept { return referenceDensity * referenceVolume(); }

        /// Checks reference scales and derived quantities at solver setup.
        bool isValid() const noexcept
        {
            const Real mass = particleMass();
            const Real support = supportRadius();
            const Real impedance = referenceDensity * soundSpeed;
            return isFinite(spacing) && spacing > 0 &&
                isFinite(smoothingLength) && smoothingLength > 0 && isFinite(support * support) &&
                isFinite(referenceDensity) && referenceDensity > 0 &&
                isFinite(soundSpeed) && soundSpeed > 0 && isFinite(soundSpeed * soundSpeed) &&
                isFinite(1 / soundSpeed) &&
                isFinite(dynamicViscosity) && dynamicViscosity >= 0 &&
                isFinite(mass) && mass > 0 && isFinite(1 / mass) &&
                isFinite(impedance) && impedance > 0 && isFinite(1 / impedance);
        }
    };
} // namespace fundem
