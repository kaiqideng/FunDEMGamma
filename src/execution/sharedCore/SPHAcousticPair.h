/// @file SPHAcousticPair.h
#pragma once

#include "math/Constants.h"

namespace fundem
{
    /// Owns impedance coefficients for a fluid pair's split SPHinXsys CK acoustic stages.
    class SPHAcousticPair
    {
    public:
        /// Scales the pair impedances from validated per-particle material values.
        /// @param referenceDensityI Density at zero gauge pressure for particle i [kg/m³].
        /// @param referenceDensityJ Density at zero gauge pressure for particle j [kg/m³].
        /// @param soundSpeedI Numerical acoustic speed for particle i [m/s].
        /// @param soundSpeedJ Numerical acoustic speed for particle j [m/s].
        FUNDEM_MATH_HD constexpr SPHAcousticPair(Real referenceDensityI,
                                                 Real referenceDensityJ,
                                                 Real soundSpeedI,
                                                 Real soundSpeedJ) noexcept
        {
            const Real impedanceI = referenceDensityI * soundSpeedI;
            const Real impedanceJ = referenceDensityJ * soundSpeedJ;
            // SPHParameters::isValid() requires each impedance to be positive and finite, so their maximum is too.
            impedanceScale_ = detail::max(impedanceI, impedanceJ);
            const Real scaledImpedanceI = impedanceI / impedanceScale_;
            const Real scaledImpedanceJ = impedanceJ / impedanceScale_;
            const Real halfScaledDensity =
                0.5 * (referenceDensityI / impedanceScale_) + 0.5 * (referenceDensityJ / impedanceScale_);

            // One scaled impedance is exactly one, so the sum and the sum of squares are at least one.
            const Real scaledImpedanceSum = scaledImpedanceI + scaledImpedanceJ;
            weightI_ = scaledImpedanceI / scaledImpedanceSum;
            weightJ_ = scaledImpedanceJ / scaledImpedanceSum;
            inverseScaledImpedance_ =
                scaledImpedanceSum / (scaledImpedanceI * scaledImpedanceI + scaledImpedanceJ * scaledImpedanceJ);
            inverseSoundSpeed_ = halfScaledDensity * inverseScaledImpedance_;
            const Real lowerImpedance = impedanceI < impedanceJ ? impedanceI : impedanceJ;
            pressureJumpImpedance_ = lowerImpedance * (2 / scaledImpedanceSum);
        }

        /// Computes the interface pressure using cross-impedance weights.
        /// @param pressureI Gauge pressure of particle i [Pa].
        /// @param pressureJ Gauge pressure of particle j [Pa].
        /// @return Weighted gauge pressure [Pa].
        FUNDEM_MATH_HD constexpr Real averagePressure(Real pressureI, Real pressureJ) const noexcept
        {
            return weightJ_ * pressureI + weightI_ * pressureJ;
        }

        /// Computes the interface normal velocity using direct impedance weights.
        /// @param normalVelocityI Velocity of particle i projected along the pair direction [m/s].
        /// @param normalVelocityJ Velocity of particle j projected along the same pair direction [m/s].
        /// @return Weighted velocity along the supplied pair direction [m/s].
        FUNDEM_MATH_HD constexpr Real averageNormalVelocity(Real normalVelocityI, Real normalVelocityJ) const noexcept
        {
            return weightI_ * normalVelocityI + weightJ_ * normalVelocityJ;
        }

        /// Computes the full CK velocity dissipation due to the pressure jump.
        /// @param pressureJump Gauge pressure of particle i minus that of particle j [Pa].
        /// @return Signed velocity jump [m/s].
        FUNDEM_MATH_HD constexpr Real dissipativeVelocityJump(Real pressureJump) const noexcept
        {
            // SPHParameters::isValid() requires positive impedances, and construction stores their maximum.
            return inverseScaledImpedance_ * (pressureJump / impedanceScale_);
        }

        /// Computes the full CK pressure dissipation due to the normal velocity jump.
        /// @param normalVelocityJump Relative velocity of i to j along the unit direction from j to i [m/s].
        /// @return Limited pressure jump [Pa]. A nonpositive velocity jump gives zero.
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
        Real impedanceScale_{}; ///< Larger acoustic impedance in the pair [kg/(m² s)].
        Real weightI_{}; ///< Fraction of the total acoustic impedance from particle i.
        Real weightJ_{}; ///< Fraction of the total acoustic impedance from particle j.
        Real inverseScaledImpedance_{}; ///< Pair inverse impedance multiplied by the impedance scale.
        Real inverseSoundSpeed_{}; ///< Effective inverse acoustic speed in the limiter [s/m].
        Real pressureJumpImpedance_{}; ///< Harmonic acoustic impedance used for pressure jumps [kg/(m² s)].
    };
} // namespace fundem
