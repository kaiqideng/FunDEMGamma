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
        // Particle setup requires positive finite h for both distance / h and 1 / h.
        const Real q = distance / smoothingLength;
        if (q >= 2)
        {
            return 0;
        }
        const Real supportFraction = 1 - 0.5 * q;
        const Real squaredFraction = supportFraction * supportFraction;
        const Real inverseH = 1 / smoothingLength;
        // The Wendland normalization divides by the positive constant 16*pi.
        return (21 / (16 * k_pi)) * inverseH * inverseH * inverseH * squaredFraction * squaredFraction * (1 + 2 * q);
    }

    /// Returns the radial derivative of the three-dimensional Wendland C2 kernel [1/m⁴].
    FUNDEM_MATH_HD inline Real computeSPHKernelDerivative(Real distance, Real smoothingLength) noexcept
    {
        // Particle setup requires positive finite h for both distance / h and 1 / h.
        const Real q = distance / smoothingLength;
        if (q >= 2)
        {
            return 0;
        }
        const Real supportFraction = 1 - 0.5 * q;
        const Real inverseH = 1 / smoothingLength;
        const Real inverseHSquared = inverseH * inverseH;
        // The Wendland derivative coefficient has the same positive constant denominator 16*pi.
        return (-105 / (16 * k_pi)) * inverseHSquared * inverseHSquared * q *
            supportFraction * supportFraction * supportFraction;
    }

    /// Returns the linear weakly compressible equation of state [Pa].
    FUNDEM_MATH_HD constexpr Real computeSPHPressure(Real density, Real referenceDensity, Real soundSpeed) noexcept
    {
        return soundSpeed * soundSpeed * (density - referenceDensity);
    }

    /// Acoustic pair coefficients for the split pressure and density stages used by SPHinXsys CK.
    class SPHAcousticPair
    {
    public:
        FUNDEM_MATH_HD constexpr SPHAcousticPair(
            Real referenceDensityI, Real referenceDensityJ, Real soundSpeedI, Real soundSpeedJ) noexcept
        {
            const Real impedanceI = referenceDensityI * soundSpeedI;
            const Real impedanceJ = referenceDensityJ * soundSpeedJ;
            // Particle setup validates both impedances as positive and finite, including their maximum.
            impedanceScale_ = detail::max(impedanceI, impedanceJ);
            const Real scaledI = impedanceI / impedanceScale_;
            const Real scaledJ = impedanceJ / impedanceScale_;
            const Real halfScaledDensity = 0.5 * (referenceDensityI / impedanceScale_) +
                0.5 * (referenceDensityJ / impedanceScale_);

            // One scaled impedance is exactly one, so both sums used as divisors are at least one.
            const Real scaledSum = scaledI + scaledJ;
            weightI_ = scaledI / scaledSum;
            weightJ_ = scaledJ / scaledSum;
            inverseScaledImpedance_ = scaledSum / (scaledI * scaledI + scaledJ * scaledJ);
            inverseSoundSpeed_ = halfScaledDensity * inverseScaledImpedance_;
            const Real lowerImpedance = impedanceI < impedanceJ ? impedanceI : impedanceJ;
            pressureJumpImpedance_ = lowerImpedance * (2 / scaledSum);
        }

        /// Uses cross-impedance weights for pressure [Pa].
        FUNDEM_MATH_HD constexpr Real averagePressure(Real pressureI, Real pressureJ) const noexcept
        {
            return weightJ_ * pressureI + weightI_ * pressureJ;
        }

        /// Uses direct impedance weights for velocities projected along the same pair direction [m/s].
        FUNDEM_MATH_HD constexpr Real averageNormalVelocity(
            Real normalVelocityI, Real normalVelocityJ) const noexcept
        {
            return weightI_ * normalVelocityI + weightJ_ * normalVelocityJ;
        }

        /// Returns the full CK velocity dissipation for p_i - p_j [m/s].
        FUNDEM_MATH_HD constexpr Real dissipativeVelocityJump(Real pressureJump) const noexcept
        {
            // Construction sets the scale to the larger of two positive, finite impedances.
            return inverseScaledImpedance_ * (pressureJump / impedanceScale_);
        }

        /// Returns the full CK pressure dissipation for (v_i - v_j) dot e_ij, with e_ij from j to i [Pa].
        FUNDEM_MATH_HD constexpr Real dissipativePressureJump(Real normalVelocityJump) const noexcept
        {
            if (normalVelocityJump <= 0)
            {
                return 0;
            }
            const Real limiterScale = 3 * (normalVelocityJump * inverseSoundSpeed_);
            const Real limiter = limiterScale < 1 ? limiterScale : 1;
            return pressureJumpImpedance_ * (normalVelocityJump * limiter);
        }

    private:
        Real impedanceScale_{};
        Real weightI_{};
        Real weightJ_{};
        Real inverseScaledImpedance_{};
        Real inverseSoundSpeed_{};
        Real pressureJumpImpedance_{};
    };

    /// Returns the harmonic mean of the two dynamic viscosities [Pa s].
    FUNDEM_MATH_HD constexpr Real computeSPHPairViscosity(Real viscosityI, Real viscosityJ) noexcept
    {
        const Real lower = viscosityI < viscosityJ ? viscosityI : viscosityJ;
        const Real upper = detail::max(viscosityI, viscosityJ);
        // The positive branch has upper >= lower > 0, making 1 + lower / upper at least one.
        return lower > 0 ? lower * (2 / (1 + lower / upper)) : 0;
    }

    /// Returns the viscous force on i from the velocity difference v_i - v_j [N].
    FUNDEM_MATH_HD constexpr Vec3 computeSPHViscousForce(
        const Vec3& velocityDifference, Real dynamicViscosity, Real kernelDerivative,
        Real distance, Real smoothingLength, Real volumeProduct) noexcept
    {
        // The validated kernel range keeps 0.01*h*h positive, even at zero separation.
        const Real regularizedSquaredDistance = distance * distance + 0.01 * smoothingLength * smoothingLength;
        return (2 * dynamicViscosity * kernelDerivative * volumeProduct * distance /
                regularizedSquaredDistance) * velocityDifference;
    }
} // namespace fundem
