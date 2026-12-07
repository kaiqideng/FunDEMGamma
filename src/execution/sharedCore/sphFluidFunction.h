/// @file sphFluidFunction.h
#pragma once

#include "math/Constants.h"
#include "math/Vec3.h"

namespace fundem
{
    /// Uses the wider kernel scale for both directions of a fluid pair.
    /// @param firstSmoothingLength Kernel scale of the first particle [m].
    /// @param secondSmoothingLength Kernel scale of the second particle [m].
    /// @return Pair smoothing length [m].
    FUNDEM_MATH_HD constexpr Real computeSPHPairSmoothingLength(Real firstSmoothingLength,
                                                                Real secondSmoothingLength) noexcept
    {
        return detail::max(firstSmoothingLength, secondSmoothingLength);
    }

    /// Evaluates the three-dimensional Wendland C2 kernel.
    /// @param distance Nonnegative pair separation [m].
    /// @param smoothingLength Positive kernel scale [m].
    /// @return Kernel value [1/m³].
    FUNDEM_MATH_HD inline Real computeSPHKernelValue(Real distance, Real smoothingLength) noexcept
    {
        // SPHParameters::isValid() requires a positive finite smoothing length for both divisions.
        const Real normalizedDistance = distance / smoothingLength;
        if (normalizedDistance >= 2)
        {
            return 0;
        }
        const Real supportFraction = 1 - 0.5 * normalizedDistance;
        const Real squaredFraction = supportFraction * supportFraction;
        const Real inverseSmoothingLength = 1 / smoothingLength;
        // The Wendland normalization divides by the positive constant 16*pi.
        return (21 / (16 * k_pi)) * inverseSmoothingLength * inverseSmoothingLength * inverseSmoothingLength *
               squaredFraction * squaredFraction * (1 + 2 * normalizedDistance);
    }

    /// Evaluates the radial derivative of the three-dimensional Wendland C2 kernel.
    /// @param distance Nonnegative pair separation [m].
    /// @param smoothingLength Positive kernel scale [m].
    /// @return Kernel derivative with respect to distance [1/m⁴].
    FUNDEM_MATH_HD inline Real computeSPHKernelDerivative(Real distance, Real smoothingLength) noexcept
    {
        // SPHParameters::isValid() requires a positive finite smoothing length for both divisions.
        const Real normalizedDistance = distance / smoothingLength;
        if (normalizedDistance >= 2)
        {
            return 0;
        }
        const Real supportFraction = 1 - 0.5 * normalizedDistance;
        const Real inverseSmoothingLength = 1 / smoothingLength;
        const Real squaredInverseSmoothingLength = inverseSmoothingLength * inverseSmoothingLength;
        // The Wendland derivative coefficient divides by the positive constant 16*pi.
        return (-105 / (16 * k_pi)) * squaredInverseSmoothingLength * squaredInverseSmoothingLength *
               normalizedDistance * supportFraction * supportFraction * supportFraction;
    }

    /// Evaluates the linear weakly compressible equation of state.
    /// @param density Current fluid density [kg/m³].
    /// @param referenceDensity Density at zero gauge pressure [kg/m³].
    /// @param soundSpeed Numerical acoustic speed [m/s].
    /// @return Gauge pressure [Pa].
    FUNDEM_MATH_HD constexpr Real computeSPHPressure(Real density, Real referenceDensity, Real soundSpeed) noexcept
    {
        return soundSpeed * soundSpeed * (density - referenceDensity);
    }

    /// Computes the harmonic mean of two dynamic viscosities.
    /// @param viscosityI Dynamic viscosity of particle i [Pa s].
    /// @param viscosityJ Dynamic viscosity of particle j [Pa s].
    /// @return Pair dynamic viscosity [Pa s]. A zero input gives zero.
    FUNDEM_MATH_HD constexpr Real computeSPHPairViscosity(Real viscosityI, Real viscosityJ) noexcept
    {
        const Real lowerViscosity = viscosityI < viscosityJ ? viscosityI : viscosityJ;
        const Real upperViscosity = detail::max(viscosityI, viscosityJ);
        // The positive branch requires upperViscosity >= lowerViscosity > 0, so both divisors are positive.
        return lowerViscosity > 0 ? lowerViscosity * (2 / (1 + lowerViscosity / upperViscosity)) : 0;
    }

    /// Computes the force on particle i from regularized pair viscosity.
    /// @param velocityDifference Velocity of particle i minus that of particle j [m/s].
    /// @param dynamicViscosity Pair dynamic viscosity [Pa s].
    /// @param kernelDerivative Radial derivative of the pair kernel [1/m⁴].
    /// @param distance Nonnegative distance between the particles [m].
    /// @param smoothingLength Positive pair kernel scale [m].
    /// @param volumeProduct Product of the two current particle volumes [m⁶].
    /// @return Pair viscous force on particle i in world coordinates [N].
    FUNDEM_MATH_HD constexpr Vec3 computeSPHViscousForce(const Vec3& velocityDifference,
                                                         Real dynamicViscosity,
                                                         Real kernelDerivative,
                                                         Real distance,
                                                         Real smoothingLength,
                                                         Real volumeProduct) noexcept
    {
        // SPHSolverCpu::initialize() checks the kernel range of positive scales from SPHParameters::isValid().
        // The resulting smoothing length keeps 0.01*h*h positive even at zero separation.
        const Real regularizedSquaredDistance = distance * distance + 0.01 * smoothingLength * smoothingLength;
        return (2 * dynamicViscosity * kernelDerivative * volumeProduct * distance / regularizedSquaredDistance) *
               velocityDifference;
    }
} // namespace fundem
