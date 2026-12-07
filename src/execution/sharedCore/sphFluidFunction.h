/// @file sphFluidFunction.h
#pragma once

#include "math/Vec3.h"

namespace fundem
{
    /// Uses the wider support for both directions of a fluid pair.
    FUNDEM_MATH_HD constexpr Real computeSPHPairSmoothingLength(Real first, Real second) noexcept
    {
        return detail::max(first, second);
    }

    /// Returns the Wendland C2 kernel in three dimensions [1/m³].
    FUNDEM_MATH_HD inline Real computeSPHKernelValue(Real distance, Real smoothingLength) noexcept
    {
        const Real q = distance / smoothingLength;
        if (q >= 2)
        {
            return 0;
        }
        const Real supportFraction = 1 - 0.5 * q;
        const Real squaredFraction = supportFraction * supportFraction;
        const Real inverseH = 1 / smoothingLength;
        return (21 / (16 * k_pi)) * inverseH * inverseH * inverseH * squaredFraction * squaredFraction * (1 + 2 * q);
    }

    /// Returns the radial derivative of the three-dimensional Wendland C2 kernel [1/m⁴].
    FUNDEM_MATH_HD inline Real computeSPHKernelDerivative(Real distance, Real smoothingLength) noexcept
    {
        const Real q = distance / smoothingLength;
        if (q >= 2)
        {
            return 0;
        }
        const Real supportFraction = 1 - 0.5 * q;
        const Real inverseH = 1 / smoothingLength;
        const Real inverseHSquared = inverseH * inverseH;
        return (-105 / (16 * k_pi)) * inverseHSquared * inverseHSquared * q *
            supportFraction * supportFraction * supportFraction;
    }

    /// Returns the linear weakly compressible equation of state [Pa].
    FUNDEM_MATH_HD constexpr Real computeSPHPressure(Real density, Real referenceDensity, Real soundSpeed) noexcept
    {
        return soundSpeed * soundSpeed * (density - referenceDensity);
    }

    struct SPHAcousticState
    {
        Real pressure;       ///< Interface pressure [Pa].
        Real normalVelocity; ///< Interface velocity along the pair normal [m/s].
    };

    /// Evaluates the SPHinXsys acoustic averages and compression-limited pressure dissipation.
    /// The supplied normal velocities use the same normal directed from particle i to particle j.
    FUNDEM_MATH_HD constexpr SPHAcousticState evaluateSPHAcousticPair(
        Real pressureI, Real pressureJ, Real normalVelocityI, Real normalVelocityJ,
        Real referenceDensityI, Real referenceDensityJ, Real soundSpeedI, Real soundSpeedJ) noexcept
    {
        const Real impedanceI = referenceDensityI * soundSpeedI;
        const Real impedanceJ = referenceDensityJ * soundSpeedJ;
        const Real impedanceScale = detail::max(impedanceI, impedanceJ);
        const Real scaledI = impedanceI / impedanceScale;
        const Real scaledJ = impedanceJ / impedanceScale;
        const Real scaledSum = scaledI + scaledJ;
        const Real weightI = scaledI / scaledSum;
        const Real weightJ = scaledJ / scaledSum;
        const Real inverseScaledImpedance = scaledSum / (scaledI * scaledI + scaledJ * scaledJ);

        const Real halfScaledDensity = 0.5 * (referenceDensityI / impedanceScale) +
            0.5 * (referenceDensityJ / impedanceScale);
        const Real inverseSoundSpeed = halfScaledDensity * inverseScaledImpedance;
        const Real compressionSpeed = detail::max(normalVelocityI - normalVelocityJ, Real{0});
        const Real limiterScale = 3 * (compressionSpeed * inverseSoundSpeed);
        const Real limiter = limiterScale < 1 ? limiterScale : 1;
        const Real lowerImpedance = impedanceI < impedanceJ ? impedanceI : impedanceJ;

        const Real pressure = weightJ * pressureI + weightI * pressureJ +
            (lowerImpedance / scaledSum) * (compressionSpeed * limiter);
        const Real normalVelocity = weightI * normalVelocityI + weightJ * normalVelocityJ +
            (0.5 * inverseScaledImpedance) * ((pressureI - pressureJ) / impedanceScale);
        return {pressure, normalVelocity};
    }

    /// Returns the harmonic mean of the two dynamic viscosities [Pa s].
    FUNDEM_MATH_HD constexpr Real computeSPHPairViscosity(Real viscosityI, Real viscosityJ) noexcept
    {
        const Real lower = viscosityI < viscosityJ ? viscosityI : viscosityJ;
        const Real upper = detail::max(viscosityI, viscosityJ);
        return lower > 0 ? lower * (2 / (1 + lower / upper)) : 0;
    }

    /// Returns the viscous force on i from the velocity difference v_i - v_j [N].
    FUNDEM_MATH_HD constexpr Vec3 computeSPHViscousForce(
        const Vec3& velocityDifference, Real dynamicViscosity, Real kernelDerivative,
        Real distance, Real smoothingLength, Real volumeProduct) noexcept
    {
        const Real regularizedSquaredDistance = distance * distance + 0.01 * smoothingLength * smoothingLength;
        return (2 * dynamicViscosity * kernelDerivative * volumeProduct * distance /
                regularizedSquaredDistance) * velocityDifference;
    }
} // namespace fundem
