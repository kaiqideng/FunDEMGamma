/// @file Constants.h
#pragma once

#include <cmath>

#if defined(__CUDACC__)
#define FUNDEM_MATH_HD __host__ __device__
#else
#define FUNDEM_MATH_HD
#endif

namespace fundem
{
    using Real = double;

    inline constexpr Real k_pi = 3.141592653589793238462643383279502884;
    inline constexpr Real k_halfPi = k_pi / 2;
    inline constexpr Real k_twoPi = 2 * k_pi;
    inline constexpr Real k_defaultTolerance = 1.0e-12;

    namespace detail
    {
#if defined(__CUDA_ARCH__)
        using ::cos;
        using ::fabs;
        using ::fma;
        using ::sin;
        using ::sqrt;
#else
        using std::cos;
        using std::fabs;
        using std::fma;
        using std::sin;
        using std::sqrt;
#endif

        /// Returns the absolute value of a scalar.
        FUNDEM_MATH_HD inline Real abs(Real value) noexcept
        {
            return fabs(value);
        }
        /// Returns the larger of two ordered scalar values.
        FUNDEM_MATH_HD constexpr Real max(Real a, Real b) noexcept
        {
            return a < b ? b : a;
        }
    } // namespace detail

    /// Converts an angle from degrees to radians.
    FUNDEM_MATH_HD constexpr Real degreesToRadians(Real degrees) noexcept
    {
        return degrees * (k_pi / 180);
    }
    /// Converts an angle from radians to degrees.
    FUNDEM_MATH_HD constexpr Real radiansToDegrees(Real radians) noexcept
    {
        return radians * (180 / k_pi);
    }

    /// Checks whether the scalar is finite.
    FUNDEM_MATH_HD inline bool isFinite(Real value) noexcept
    {
#if defined(__CUDA_ARCH__)
        return ::isfinite(value);
#else
        return std::isfinite(value);
#endif
    }

    /// Tests whether a scalar is finite and zero or positive.
    FUNDEM_MATH_HD inline bool isFiniteNonnegative(Real value) noexcept
    {
        return isFinite(value) && value >= 0;
    }

    /// Checks whether a finite scalar is within the absolute tolerance of zero.
    FUNDEM_MATH_HD inline bool isNearlyZero(Real value, Real tolerance = k_defaultTolerance) noexcept
    {
        return isFinite(value) && isFinite(tolerance) && detail::abs(value) <= detail::abs(tolerance);
    }

    /// Compares finite values with an absolute tolerance plus a relative tolerance scaled by max(1, |a|, |b|).
    /// With finite tolerances, equal signed infinities compare equal and NaNs compare unequal.
    FUNDEM_MATH_HD inline bool isNearlyEqual(
        Real a,
        Real b,
        Real absoluteTolerance = k_defaultTolerance,
        Real relativeTolerance = k_defaultTolerance) noexcept
    {
        if (!isFinite(absoluteTolerance) || !isFinite(relativeTolerance))
        {
            return false;
        }
        if (a == b)
        {
            return true;
        }
        if (!isFinite(a) || !isFinite(b))
        {
            return false;
        }
        const Real absolute = detail::abs(absoluteTolerance);
        const Real relative = detail::abs(relativeTolerance);
        const Real scale = detail::max(1, detail::max(detail::abs(a), detail::abs(b)));
        return detail::abs(a - b) <= absolute + relative * scale;
    }
} // namespace fundem
