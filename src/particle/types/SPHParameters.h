/// @file SPHParameters.h
#pragma once

#include "math/Constants.h"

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

        /// Returns the Wendland kernel support radius [m].
        constexpr Real supportRadius() const noexcept
        {
            return 2 * smoothingLength;
        }

        /// Returns the initial volume represented by one particle [m³].
        constexpr Real referenceVolume() const noexcept
        {
            return spacing * spacing * spacing;
        }

        /// Returns the mass associated with the reference volume and density [kg].
        constexpr Real particleMass() const noexcept
        {
            return referenceDensity * referenceVolume();
        }

        /// Checks the positive reference scales, nonnegative viscosity and finite derived quantities used by SPH.
        bool isValid() const noexcept;
    };
} // namespace fundem
