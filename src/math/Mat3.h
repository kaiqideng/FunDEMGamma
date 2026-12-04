/// @file Mat3.h
#pragma once

#include "Constants.h"
#include "Vec3.h"

#include <cassert>
#include <cstddef>
#include <type_traits>

namespace fundem
{
    /// A row-major 3-by-3 matrix acting on column vectors.
    struct Mat3
    {
        Real values[9]{};  ///< Entries stored in row-major order.

        /// Creates the zero matrix.
        FUNDEM_MATH_HD constexpr Mat3() noexcept
        {
        }
        /// Stores the nine entries in row-major order.
        FUNDEM_MATH_HD constexpr Mat3(
            Real a00,
            Real a01,
            Real a02,
            Real a10,
            Real a11,
            Real a12,
            Real a20,
            Real a21,
            Real a22) noexcept
            : values{a00, a01, a02, a10, a11, a12, a20, a21, a22}
        {
        }

        /// Returns the zero matrix.
        FUNDEM_MATH_HD static constexpr Mat3 zero() noexcept
        {
            return {};
        }
        /// Returns the identity matrix.
        FUNDEM_MATH_HD static constexpr Mat3 identity() noexcept
        {
            return diagonal({1, 1, 1});
        }
        /// Builds a diagonal matrix from the three vector components.
        FUNDEM_MATH_HD static constexpr Mat3 diagonal(const Vec3& v) noexcept
        {
            return {v.x, 0, 0, 0, v.y, 0, 0, 0, v.z};
        }
        /// Returns the number of stored matrix entries.
        FUNDEM_MATH_HD static constexpr std::size_t size() noexcept
        {
            return 9;
        }
        /// Returns a writable pointer to the contiguous row-major entries.
        FUNDEM_MATH_HD constexpr Real* data() noexcept
        {
            return values;
        }
        /// Returns a read-only pointer to the contiguous row-major entries.
        FUNDEM_MATH_HD constexpr const Real* data() const noexcept
        {
            return values;
        }
        /// Accesses an entry by its row-major linear index.
        FUNDEM_MATH_HD constexpr Real& operator[](std::size_t i) noexcept
        {
            assert(i < size());
            return values[i];
        }
        /// Accesses an entry by its row-major linear index.
        FUNDEM_MATH_HD constexpr const Real& operator[](std::size_t i) const noexcept
        {
            assert(i < size());
            return values[i];
        }
        /// Accesses the entry at a zero-based row and column.
        FUNDEM_MATH_HD constexpr Real& operator()(std::size_t row, std::size_t column) noexcept
        {
            assert(row < 3 && column < 3);
            return values[3 * row + column];
        }
        /// Accesses the entry at a zero-based row and column.
        FUNDEM_MATH_HD constexpr const Real& operator()(std::size_t row, std::size_t column) const noexcept
        {
            assert(row < 3 && column < 3);
            return values[3 * row + column];
        }
        /// Copies the entries of the selected zero-based row.
        FUNDEM_MATH_HD constexpr Vec3 row(std::size_t i) const noexcept
        {
            return {(*this)(i, 0), (*this)(i, 1), (*this)(i, 2)};
        }
        /// Copies the entries of the selected zero-based column.
        FUNDEM_MATH_HD constexpr Vec3 column(std::size_t j) const noexcept
        {
            return {(*this)(0, j), (*this)(1, j), (*this)(2, j)};
        }

        /// Adds corresponding entries in place.
        FUNDEM_MATH_HD constexpr Mat3& operator+=(const Mat3& other) noexcept
        {
            for (std::size_t i = 0; i < size(); ++i)
            {
                values[i] += other[i];
            }
            return *this;
        }
        /// Subtracts corresponding entries in place.
        FUNDEM_MATH_HD constexpr Mat3& operator-=(const Mat3& other) noexcept
        {
            for (std::size_t i = 0; i < size(); ++i)
            {
                values[i] -= other[i];
            }
            return *this;
        }
        /// Scales all entries in place.
        FUNDEM_MATH_HD constexpr Mat3& operator*=(Real factor) noexcept
        {
            for (Real& v : values)
            {
                v *= factor;
            }
            return *this;
        }
        /// Scalar division requires a nonzero divisor.
        FUNDEM_MATH_HD constexpr Mat3& operator/=(Real divisor) noexcept
        {
            assert(divisor != 0);
            for (Real& v : values)
            {
                v /= divisor;
            }
            return *this;
        }
    };

    static_assert(std::is_standard_layout_v<Mat3> && std::is_trivially_copyable_v<Mat3>);
    static_assert(sizeof(Mat3) == 9 * sizeof(Real));

    /// Compares all entries for exact equality.
    FUNDEM_MATH_HD constexpr bool operator==(const Mat3& a, const Mat3& b) noexcept
    {
        for (std::size_t i = 0; i < Mat3::size(); ++i)
        {
            if (a[i] != b[i])
            {
                return false;
            }
        }
        return true;
    }
    /// Checks whether any corresponding entries differ.
    FUNDEM_MATH_HD constexpr bool operator!=(const Mat3& a, const Mat3& b) noexcept
    {
        return !(a == b);
    }
    /// Adds corresponding entries.
    FUNDEM_MATH_HD constexpr Mat3 operator+(const Mat3& a, const Mat3& b) noexcept
    {
        Mat3 result = a;
        result += b;
        return result;
    }
    /// Subtracts corresponding entries.
    FUNDEM_MATH_HD constexpr Mat3 operator-(const Mat3& a, const Mat3& b) noexcept
    {
        Mat3 result = a;
        result -= b;
        return result;
    }
    /// Negates all entries.
    FUNDEM_MATH_HD constexpr Mat3 operator-(Mat3 a) noexcept
    {
        return a *= -1;
    }
    /// Scales each entry by the scalar.
    FUNDEM_MATH_HD constexpr Mat3 operator*(Mat3 a, Real factor) noexcept
    {
        return a *= factor;
    }
    /// Scales each entry by the scalar.
    FUNDEM_MATH_HD constexpr Mat3 operator*(Real factor, Mat3 a) noexcept
    {
        return a *= factor;
    }
    /// Divides each entry by a nonzero scalar.
    FUNDEM_MATH_HD constexpr Mat3 operator/(Mat3 a, Real divisor) noexcept
    {
        return a /= divisor;
    }

    /// Applies the matrix to a column vector.
    FUNDEM_MATH_HD constexpr Vec3 operator*(const Mat3& a, const Vec3& v) noexcept
    {
        return {dot(a.row(0), v), dot(a.row(1), v), dot(a.row(2), v)};
    }
    /// Multiplies matrices in row-by-column order.
    FUNDEM_MATH_HD constexpr Mat3 operator*(const Mat3& a, const Mat3& b) noexcept
    {
        Mat3 result;
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                result(row, column) = dot(a.row(row), b.column(column));
            }
        }
        return result;
    }

    /// Returns the sum of the diagonal entries.
    FUNDEM_MATH_HD constexpr Real trace(const Mat3& a) noexcept
    {
        return a(0, 0) + a(1, 1) + a(2, 2);
    }
    /// Returns the matrix with rows and columns exchanged.
    FUNDEM_MATH_HD constexpr Mat3 transposed(const Mat3& a) noexcept
    {
        return {a(0, 0), a(1, 0), a(2, 0),
                a(0, 1), a(1, 1), a(2, 1),
                a(0, 2), a(1, 2), a(2, 2)};
    }
    /// Computes the determinant by the scalar triple product of the rows.
    FUNDEM_MATH_HD constexpr Real determinant(const Mat3& a) noexcept
    {
        return dot(a.row(0), cross(a.row(1), a.row(2)));
    }
    /// Returns the matrix with entries a[i] * b[j].
    FUNDEM_MATH_HD constexpr Mat3 outerProduct(const Vec3& a, const Vec3& b) noexcept
    {
        return {a.x * b.x, a.x * b.y, a.x * b.z,
                a.y * b.x, a.y * b.y, a.y * b.z,
                a.z * b.x, a.z * b.y, a.z * b.z};
    }
    /// Produces the matrix whose product with v equals cross(a, v).
    FUNDEM_MATH_HD constexpr Mat3 crossProductMatrix(const Vec3& a) noexcept
    {
        return {0, -a.z, a.y, a.z, 0, -a.x, -a.y, a.x, 0};
    }

    /// Checks whether every matrix entry is finite.
    FUNDEM_MATH_HD inline bool isFinite(const Mat3& a) noexcept
    {
        for (Real v : a.values)
        {
            if (!isFinite(v))
            {
                return false;
            }
        }
        return true;
    }
    /// Tests positive definiteness of a finite symmetric matrix by its leading principal minors.
    FUNDEM_MATH_HD inline bool isSymmetricPositiveDefinite(const Mat3& a) noexcept
    {
        return isFinite(a) && a == transposed(a) && a(0, 0) > 0 &&
               a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0) > 0 && determinant(a) > 0;
    }

    /// Compares corresponding matrix entries using the scalar absolute and relative tolerances.
    FUNDEM_MATH_HD inline bool isNearlyEqual(
        const Mat3& a,
        const Mat3& b,
        Real absoluteTolerance = k_defaultTolerance,
        Real relativeTolerance = k_defaultTolerance) noexcept
    {
        for (std::size_t i = 0; i < Mat3::size(); ++i)
        {
            if (!isNearlyEqual(a[i], b[i], absoluteTolerance, relativeTolerance))
            {
                return false;
            }
        }
        return true;
    }

    /// Inverts a finite matrix whose estimated reciprocal condition exceeds the tolerance.
    /// @param[out] result Inverse of a on success. Retains its previous value on failure.
    /// @param a Matrix to invert.
    /// @param relativeTolerance Threshold on the estimated reciprocal condition.
    FUNDEM_MATH_HD inline bool tryInverse(
        Mat3& result,
        const Mat3& a,
        Real relativeTolerance = k_defaultTolerance) noexcept
    {
        if (!isFinite(a) || !isFinite(relativeTolerance))
        {
            return false;
        }

        const Vec3 c0 = cross(a.row(1), a.row(2));
        const Vec3 c1 = cross(a.row(2), a.row(0));
        const Vec3 c2 = cross(a.row(0), a.row(1));
        const Real det = dot(a.row(0), c0);
        const Mat3 adjugate{c0.x, c1.x, c2.x, c0.y, c1.y, c2.y, c0.z, c1.z, c2.z};

        // The threshold is nonnegative, so a zero determinant is rejected even at zero tolerance.
        // It scales with the cube of the entries, just like the determinant.
        Real maxEntry = 0;
        Real maxCofactor = 0;
        for (std::size_t i = 0; i < Mat3::size(); ++i)
        {
            maxEntry = detail::max(maxEntry, detail::abs(a[i]));
            maxCofactor = detail::max(maxCofactor, detail::abs(adjugate[i]));
        }
        if (detail::abs(det) <= detail::abs(relativeTolerance) * maxEntry * maxCofactor)
        {
            return false;
        }
        result = adjugate / det;
        return true;
    }
} // namespace fundem
