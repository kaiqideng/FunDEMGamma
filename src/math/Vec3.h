/// @file Vec3.h
#pragma once

#include "Constants.h"

#include <cassert>
#include <cstddef>
#include <type_traits>

namespace fundem
{
    /// Three Cartesian components with identical host and device storage.
    struct Vec3
    {
        Real x{};
        Real y{};
        Real z{};

        /// Creates the zero vector.
        FUNDEM_MATH_HD constexpr Vec3() noexcept
        {
        }
        /// Stores the Cartesian components in x, y, z order.
        FUNDEM_MATH_HD constexpr Vec3(Real xValue, Real yValue, Real zValue) noexcept
            : x(xValue), y(yValue), z(zValue)
        {
        }
        /// Sets all three components to the supplied value.
        FUNDEM_MATH_HD explicit constexpr Vec3(Real value) noexcept : Vec3(value, value, value)
        {
        }

        /// Returns the zero vector.
        FUNDEM_MATH_HD static constexpr Vec3 zero() noexcept
        {
            return {};
        }
        /// Returns a vector with every component equal to one.
        FUNDEM_MATH_HD static constexpr Vec3 one() noexcept
        {
            return {1, 1, 1};
        }
        /// Returns the unit vector along the positive x axis.
        FUNDEM_MATH_HD static constexpr Vec3 unitX() noexcept
        {
            return {1, 0, 0};
        }
        /// Returns the unit vector along the positive y axis.
        FUNDEM_MATH_HD static constexpr Vec3 unitY() noexcept
        {
            return {0, 1, 0};
        }
        /// Returns the unit vector along the positive z axis.
        FUNDEM_MATH_HD static constexpr Vec3 unitZ() noexcept
        {
            return {0, 0, 1};
        }
        /// Returns the number of Cartesian components.
        FUNDEM_MATH_HD static constexpr std::size_t size() noexcept
        {
            return 3;
        }

        /// Accesses a component in x, y, z order.
        FUNDEM_MATH_HD constexpr Real& operator[](std::size_t index) noexcept
        {
            assert(index < size());
            return index == 0 ? x : (index == 1 ? y : z);
        }

        /// Accesses a component in x, y, z order.
        FUNDEM_MATH_HD constexpr const Real& operator[](std::size_t index) const noexcept
        {
            assert(index < size());
            return index == 0 ? x : (index == 1 ? y : z);
        }

        /// Adds corresponding components in place.
        FUNDEM_MATH_HD constexpr Vec3& operator+=(const Vec3& rhs) noexcept
        {
            x += rhs.x;
            y += rhs.y;
            z += rhs.z;
            return *this;
        }

        /// Subtracts corresponding components in place.
        FUNDEM_MATH_HD constexpr Vec3& operator-=(const Vec3& rhs) noexcept
        {
            x -= rhs.x;
            y -= rhs.y;
            z -= rhs.z;
            return *this;
        }

        /// Scales all components in place.
        FUNDEM_MATH_HD constexpr Vec3& operator*=(Real scalar) noexcept
        {
            x *= scalar;
            y *= scalar;
            z *= scalar;
            return *this;
        }

        /// Scalar division requires a nonzero divisor.
        FUNDEM_MATH_HD constexpr Vec3& operator/=(Real scalar) noexcept
        {
            assert(scalar != 0);
            x /= scalar;
            y /= scalar;
            z /= scalar;
            return *this;
        }
    };

    static_assert(std::is_standard_layout_v<Vec3> && std::is_trivially_copyable_v<Vec3>);
    static_assert(sizeof(Vec3) == 3 * sizeof(Real));

    /// Compares all components for exact equality.
    FUNDEM_MATH_HD constexpr bool operator==(const Vec3& a, const Vec3& b) noexcept
    {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }
    /// Checks whether any corresponding components differ.
    FUNDEM_MATH_HD constexpr bool operator!=(const Vec3& a, const Vec3& b) noexcept
    {
        return !(a == b);
    }
    /// Adds corresponding components.
    FUNDEM_MATH_HD constexpr Vec3 operator+(const Vec3& a, const Vec3& b) noexcept
    {
        Vec3 result = a;
        result += b;
        return result;
    }
    /// Subtracts corresponding components.
    FUNDEM_MATH_HD constexpr Vec3 operator-(const Vec3& a, const Vec3& b) noexcept
    {
        Vec3 result = a;
        result -= b;
        return result;
    }
    /// Negates all components.
    FUNDEM_MATH_HD constexpr Vec3 operator-(const Vec3& v) noexcept
    {
        return {-v.x, -v.y, -v.z};
    }
    /// Scales each component by the scalar.
    FUNDEM_MATH_HD constexpr Vec3 operator*(Vec3 v, Real scalar) noexcept
    {
        return v *= scalar;
    }
    /// Scales each component by the scalar.
    FUNDEM_MATH_HD constexpr Vec3 operator*(Real scalar, Vec3 v) noexcept
    {
        return v *= scalar;
    }
    /// Divides each component by a nonzero scalar.
    FUNDEM_MATH_HD constexpr Vec3 operator/(Vec3 v, Real scalar) noexcept
    {
        return v /= scalar;
    }

    /// Returns the Euclidean dot product.
    FUNDEM_MATH_HD constexpr Real dot(const Vec3& a, const Vec3& b) noexcept
    {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    /// Returns the right-handed cross product.
    FUNDEM_MATH_HD constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept
    {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    }

    /// Multiplies corresponding components.
    FUNDEM_MATH_HD constexpr Vec3 hadamardProduct(const Vec3& a, const Vec3& b) noexcept
    {
        return {a.x * b.x, a.y * b.y, a.z * b.z};
    }
    /// Selects the smaller value of each component pair.
    FUNDEM_MATH_HD constexpr Vec3 componentMin(const Vec3& a, const Vec3& b) noexcept
    {
        return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z};
    }
    /// Selects the larger value of each component pair.
    FUNDEM_MATH_HD constexpr Vec3 componentMax(const Vec3& a, const Vec3& b) noexcept
    {
        return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z};
    }

    /// Checks whether all three components are finite.
    FUNDEM_MATH_HD inline bool isFinite(const Vec3& v) noexcept
    {
        return isFinite(v.x) && isFinite(v.y) && isFinite(v.z);
    }

    /// Returns the squared Euclidean length.
    FUNDEM_MATH_HD constexpr Real normSquared(const Vec3& v) noexcept
    {
        return dot(v, v);
    }

    /// Returns the Euclidean length.
    FUNDEM_MATH_HD inline Real norm(const Vec3& v) noexcept
    {
        return detail::sqrt(normSquared(v));
    }

    /// Returns the squared Euclidean separation.
    FUNDEM_MATH_HD constexpr Real distanceSquared(const Vec3& a, const Vec3& b) noexcept
    {
        return normSquared(a - b);
    }
    /// Returns the Euclidean separation.
    FUNDEM_MATH_HD inline Real distance(const Vec3& a, const Vec3& b) noexcept
    {
        return norm(a - b);
    }

    /// Normalizes a finite vector whose length exceeds the absolute tolerance.
    /// @param[in,out] v Vector to normalize. Retains its original components on failure.
    /// @param tolerance Length threshold in the same units as v.
    FUNDEM_MATH_HD inline bool tryNormalize(Vec3& v, Real tolerance = k_defaultTolerance) noexcept
    {
        if (!isFinite(v) || !isFinite(tolerance))
        {
            return false;
        }
        const Real length = norm(v);
        if (length <= detail::abs(tolerance))
        {
            return false;
        }
        v /= length;
        return true;
    }

    /// Returns a unit vector or zero if normalization fails.
    FUNDEM_MATH_HD inline Vec3 normalizedOrZero(Vec3 v, Real tolerance = k_defaultTolerance) noexcept
    {
        return tryNormalize(v, tolerance) ? v : Vec3::zero();
    }

    /// Compares corresponding components using the scalar absolute and relative tolerances.
    FUNDEM_MATH_HD inline bool isNearlyEqual(
        const Vec3& a,
        const Vec3& b,
        Real absoluteTolerance = k_defaultTolerance,
        Real relativeTolerance = k_defaultTolerance) noexcept
    {
        return isNearlyEqual(a.x, b.x, absoluteTolerance, relativeTolerance) &&
               isNearlyEqual(a.y, b.y, absoluteTolerance, relativeTolerance) &&
               isNearlyEqual(a.z, b.z, absoluteTolerance, relativeTolerance);
    }

    /// Linearly interpolates from a to b, extrapolating for fractions outside [0, 1].
    FUNDEM_MATH_HD constexpr Vec3 lerp(const Vec3& a, const Vec3& b, Real fraction) noexcept
    {
        return a + (b - a) * fraction;
    }
} // namespace fundem
