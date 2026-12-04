/// @file Quaternion.h
#pragma once

#include "Constants.h"
#include "Mat3.h"
#include "Vec3.h"

#include <cassert>
#include <type_traits>

namespace fundem
{
    /// Hamilton quaternion in (w, x, y, z) order. A unit orientation rotates local vectors into world coordinates.
    struct Quaternion
    {
        Real w{1.0}; ///< Scalar part.
        Real x{};
        Real y{};
        Real z{};

        /// Creates the identity orientation.
        FUNDEM_MATH_HD constexpr Quaternion() noexcept
        {
        }
        /// Stores the Hamilton components in scalar-first order.
        FUNDEM_MATH_HD constexpr Quaternion(Real wValue, Real xValue, Real yValue, Real zValue) noexcept
            : w(wValue), x(xValue), y(yValue), z(zValue)
        {
        }

        /// Returns the unit quaternion for the identity rotation.
        FUNDEM_MATH_HD static constexpr Quaternion identity() noexcept
        {
            return {};
        }
        /// Returns a quaternion whose four components are zero.
        FUNDEM_MATH_HD static constexpr Quaternion zero() noexcept
        {
            return {0.0, 0.0, 0.0, 0.0};
        }

        /// Constructs an active rotation about a finite unit axis.
        /// @param unitAxis Unit rotation axis.
        /// @param angle Rotation angle [rad].
        FUNDEM_MATH_HD static Quaternion fromUnitAxisAngle(const Vec3& unitAxis, Real angle) noexcept
        {
            const Real halfAngle = 0.5 * angle;
            const Real sine = detail::sin(halfAngle);
            return {detail::cos(halfAngle), unitAxis.x * sine, unitAxis.y * sine, unitAxis.z * sine};
        }

        /// Constructs an active rotation from an axis and a finite angle.
        /// @param[out] result Rotation quaternion on success. Retains its previous value on failure.
        /// @param axis Rotation axis to normalize.
        /// @param angle Rotation angle [rad].
        /// @param tolerance Minimum axis length in the same units as axis.
        FUNDEM_MATH_HD static bool tryFromAxisAngle(
            Quaternion& result,
            const Vec3& axis,
            Real angle,
            Real tolerance = k_defaultTolerance) noexcept
        {
            Vec3 unitAxis = axis;
            if (!isFinite(angle) || !tryNormalize(unitAxis, tolerance))
            {
                return false;
            }
            result = fromUnitAxisAngle(unitAxis, angle);
            return true;
        }

        /// Constructs a rotation from a vector whose direction gives the rotation axis.
        /// @param[out] result Rotation quaternion on success. Retains its previous value on failure.
        /// @param rotationVector Rotation vector whose length gives the rotation angle [rad].
        /// @param tolerance Angle threshold at or below which the rotation is the identity [rad].
        FUNDEM_MATH_HD static bool tryFromRotationVector(
            Quaternion& result,
            const Vec3& rotationVector,
            Real tolerance = k_defaultTolerance) noexcept
        {
            if (!isFinite(rotationVector) || !isFinite(tolerance))
            {
                return false;
            }
            const Real angle = norm(rotationVector);
            result = angle <= detail::abs(tolerance) ? identity() : fromUnitAxisAngle(rotationVector / angle, angle);
            return true;
        }

        /// Adds corresponding components in place.
        FUNDEM_MATH_HD constexpr Quaternion& operator+=(const Quaternion& rhs) noexcept
        {
            w += rhs.w;
            x += rhs.x;
            y += rhs.y;
            z += rhs.z;
            return *this;
        }

        /// Subtracts corresponding components in place.
        FUNDEM_MATH_HD constexpr Quaternion& operator-=(const Quaternion& rhs) noexcept
        {
            w -= rhs.w;
            x -= rhs.x;
            y -= rhs.y;
            z -= rhs.z;
            return *this;
        }

        /// Scales all components in place.
        FUNDEM_MATH_HD constexpr Quaternion& operator*=(Real scalar) noexcept
        {
            w *= scalar;
            x *= scalar;
            y *= scalar;
            z *= scalar;
            return *this;
        }

        /// Scalar division requires a nonzero divisor.
        FUNDEM_MATH_HD constexpr Quaternion& operator/=(Real scalar) noexcept
        {
            assert(scalar != 0);
            w /= scalar;
            x /= scalar;
            y /= scalar;
            z /= scalar;
            return *this;
        }
    };

    static_assert(std::is_standard_layout_v<Quaternion> && std::is_trivially_copyable_v<Quaternion>);
    static_assert(sizeof(Quaternion) == 4 * sizeof(Real));

    /// Compares all components for exact equality.
    FUNDEM_MATH_HD constexpr bool operator==(const Quaternion& lhs, const Quaternion& rhs) noexcept
    {
        return lhs.w == rhs.w && lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z;
    }

    /// Checks whether any corresponding components differ.
    FUNDEM_MATH_HD constexpr bool operator!=(const Quaternion& lhs, const Quaternion& rhs) noexcept
    {
        return !(lhs == rhs);
    }
    /// Adds corresponding components.
    FUNDEM_MATH_HD constexpr Quaternion operator+(const Quaternion& lhs, const Quaternion& rhs) noexcept
    {
        Quaternion result = lhs;
        result += rhs;
        return result;
    }
    /// Subtracts corresponding components.
    FUNDEM_MATH_HD constexpr Quaternion operator-(const Quaternion& lhs, const Quaternion& rhs) noexcept
    {
        Quaternion result = lhs;
        result -= rhs;
        return result;
    }
    /// Negates all components.
    FUNDEM_MATH_HD constexpr Quaternion operator-(const Quaternion& q) noexcept
    {
        return {-q.w, -q.x, -q.y, -q.z};
    }
    /// Scales each component by the scalar.
    FUNDEM_MATH_HD constexpr Quaternion operator*(Quaternion q, Real scalar) noexcept
    {
        return q *= scalar;
    }
    /// Scales each component by the scalar.
    FUNDEM_MATH_HD constexpr Quaternion operator*(Real scalar, Quaternion q) noexcept
    {
        return q *= scalar;
    }
    /// Divides each component by a nonzero scalar.
    FUNDEM_MATH_HD constexpr Quaternion operator/(Quaternion q, Real scalar) noexcept
    {
        return q /= scalar;
    }

    /// Hamilton product. For unit orientations, lhs * rhs applies rhs first.
    FUNDEM_MATH_HD constexpr Quaternion operator*(const Quaternion& lhs, const Quaternion& rhs) noexcept
    {
        return {lhs.w * rhs.w - lhs.x * rhs.x - lhs.y * rhs.y - lhs.z * rhs.z,
                lhs.w * rhs.x + lhs.x * rhs.w + lhs.y * rhs.z - lhs.z * rhs.y,
                lhs.w * rhs.y - lhs.x * rhs.z + lhs.y * rhs.w + lhs.z * rhs.x,
                lhs.w * rhs.z + lhs.x * rhs.y - lhs.y * rhs.x + lhs.z * rhs.w};
    }

    /// Returns the four-component Euclidean dot product.
    FUNDEM_MATH_HD constexpr Real dot(const Quaternion& lhs, const Quaternion& rhs) noexcept
    {
        return lhs.w * rhs.w + lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z;
    }

    /// Returns the squared quaternion norm.
    FUNDEM_MATH_HD constexpr Real normSquared(const Quaternion& q) noexcept
    {
        return dot(q, q);
    }
    /// Returns the quaternion with the signs of its vector components reversed.
    FUNDEM_MATH_HD constexpr Quaternion conjugate(const Quaternion& q) noexcept
    {
        return {q.w, -q.x, -q.y, -q.z};
    }

    /// Checks whether all four quaternion components are finite.
    FUNDEM_MATH_HD inline bool isFinite(const Quaternion& q) noexcept
    {
        return isFinite(q.w) && isFinite(q.x) && isFinite(q.y) && isFinite(q.z);
    }

    /// Returns the quaternion norm.
    FUNDEM_MATH_HD inline Real norm(const Quaternion& q) noexcept
    {
        return detail::sqrt(normSquared(q));
    }

    /// Normalizes a finite quaternion whose length exceeds the absolute tolerance.
    /// @param[in,out] q Quaternion to normalize. Retains its original components on failure.
    /// @param tolerance Absolute threshold on the quaternion norm.
    FUNDEM_MATH_HD inline bool tryNormalize(Quaternion& q, Real tolerance = k_defaultTolerance) noexcept
    {
        if (!isFinite(q) || !isFinite(tolerance))
        {
            return false;
        }
        const Real length = norm(q);
        if (length <= detail::abs(tolerance))
        {
            return false;
        }
        q /= length;
        return true;
    }

    /// Returns a unit quaternion or the identity if normalization fails.
    FUNDEM_MATH_HD inline Quaternion normalizedOrIdentity(Quaternion q, Real tolerance = k_defaultTolerance) noexcept
    {
        return tryNormalize(q, tolerance) ? q : Quaternion::identity();
    }

    /// Inverts a finite quaternion whose norm exceeds the tolerance.
    /// @param[out] result Inverse of q on success. Retains its previous value on failure.
    /// @param q Quaternion to invert.
    /// @param tolerance Absolute threshold on the quaternion norm.
    FUNDEM_MATH_HD inline bool tryInverse(
        Quaternion& result,
        const Quaternion& q,
        Real tolerance = k_defaultTolerance) noexcept
    {
        if (!isFinite(q) || !isFinite(tolerance))
        {
            return false;
        }
        const Real squaredLength = normSquared(q);
        if (squaredLength <= tolerance * tolerance)
        {
            return false;
        }
        result = conjugate(q) / squaredLength;
        return true;
    }

    /// Rotates a local vector into the world frame using a finite unit orientation.
    FUNDEM_MATH_HD inline Vec3 rotateUnit(const Quaternion& orientation, const Vec3& vector) noexcept
    {
        const Vec3 imaginary{orientation.x, orientation.y, orientation.z};
        const Vec3 twiceCross = 2.0 * cross(imaginary, vector);
        return vector + orientation.w * twiceCross + cross(imaginary, twiceCross);
    }

    /// Rotates a world vector into the local frame using a finite unit orientation.
    FUNDEM_MATH_HD inline Vec3 inverseRotateUnit(const Quaternion& orientation, const Vec3& vector) noexcept
    {
        return rotateUnit(conjugate(orientation), vector);
    }

    /// Rotates a local vector into the world frame after normalizing the orientation.
    /// @param[out] result World vector on success. Retains its previous value on failure.
    /// @param orientation Local-to-world orientation.
    /// @param vector Local vector.
    /// @param tolerance Absolute threshold on the orientation norm.
    FUNDEM_MATH_HD inline bool tryRotate(
        Vec3& result,
        const Quaternion& orientation,
        const Vec3& vector,
        Real tolerance = k_defaultTolerance) noexcept
    {
        Quaternion unit = orientation;
        if (!isFinite(vector) || !tryNormalize(unit, tolerance))
        {
            return false;
        }
        result = rotateUnit(unit, vector);
        return true;
    }

    /// Rotates a world vector into the local frame after normalizing the orientation.
    /// @param[out] result Local vector on success. Retains its previous value on failure.
    /// @param orientation Local-to-world orientation.
    /// @param vector World vector.
    /// @param tolerance Absolute threshold on the orientation norm.
    FUNDEM_MATH_HD inline bool tryInverseRotate(
        Vec3& result,
        const Quaternion& orientation,
        const Vec3& vector,
        Real tolerance = k_defaultTolerance) noexcept
    {
        return tryRotate(result, conjugate(orientation), vector, tolerance);
    }

    /// Returns the local-to-world rotation matrix for a finite unit orientation.
    FUNDEM_MATH_HD constexpr Mat3 rotationMatrixUnit(const Quaternion& q) noexcept
    {
        const Real xx = q.x * q.x;
        const Real yy = q.y * q.y;
        const Real zz = q.z * q.z;
        const Real xy = q.x * q.y;
        const Real xz = q.x * q.z;
        const Real yz = q.y * q.z;
        const Real wx = q.w * q.x;
        const Real wy = q.w * q.y;
        const Real wz = q.w * q.z;
        return {1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),         2.0 * (xz + wy),
                2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz),   2.0 * (yz - wx),
                2.0 * (xz - wy),       2.0 * (yz + wx),         1.0 - 2.0 * (xx + yy)};
    }

    /// Builds a rotation matrix after normalizing the orientation.
    /// @param[out] result Local-to-world rotation matrix on success. Retains its previous value on failure.
    /// @param orientation Local-to-world orientation.
    /// @param tolerance Absolute threshold on the orientation norm.
    FUNDEM_MATH_HD inline bool tryRotationMatrix(
        Mat3& result,
        const Quaternion& orientation,
        Real tolerance = k_defaultTolerance) noexcept
    {
        Quaternion unit = orientation;
        if (!tryNormalize(unit, tolerance))
        {
            return false;
        }
        result = rotationMatrixUnit(unit);
        return true;
    }

    namespace detail
    {
        /// Evaluates the Euler step before quaternion normalization.
        /// @tparam t_inWorldFrame True for world-frame angular velocity or false for body-frame velocity.
        template <bool t_inWorldFrame>
        FUNDEM_MATH_HD inline Quaternion computeAngularVelocityEulerStep(
            const Quaternion& orientation,
            const Vec3& angularVelocity,
            Real timeStep) noexcept
        {
            const Quaternion omega{0, angularVelocity.x, angularVelocity.y, angularVelocity.z};
            const Quaternion derivative = t_inWorldFrame ? omega * orientation : orientation * omega;
            return orientation + (0.5 * timeStep) * derivative;
        }

        /// Takes a normalized Euler step in the selected angular velocity frame.
        /// @tparam t_inWorldFrame True for world-frame angular velocity or false for body-frame velocity.
        /// @param[out] result Updated unit orientation on success. Retains its previous value on failure.
        /// @param orientation Current local-to-world orientation.
        /// @param angularVelocity Angular velocity in the selected frame [rad/s].
        /// @param timeStep Integration interval [s].
        /// @param tolerance Absolute threshold on the updated quaternion norm.
        template <bool t_inWorldFrame>
        FUNDEM_MATH_HD inline bool tryIntegrateAngularVelocity(
            Quaternion& result,
            const Quaternion& orientation,
            const Vec3& angularVelocity,
            Real timeStep,
            Real tolerance) noexcept
        {
            if (!isFinite(orientation) || !isFinite(angularVelocity) || !isFinite(timeStep))
            {
                return false;
            }
            Quaternion next = computeAngularVelocityEulerStep<t_inWorldFrame>(orientation, angularVelocity, timeStep);
            if (!tryNormalize(next, tolerance))
            {
                return false;
            }
            result = next;
            return true;
        }
    } // namespace detail

    /// Advances the orientation by a normalized Euler step using world-frame angular velocity.
    /// @param[out] result Updated unit orientation on success. Retains its previous value on failure.
    /// @param orientation Current local-to-world orientation.
    /// @param angularVelocity World-frame angular velocity [rad/s].
    /// @param timeStep Integration interval [s].
    /// @param tolerance Absolute threshold on the updated quaternion norm.
    FUNDEM_MATH_HD inline bool tryIntegrateWorldAngularVelocity(
        Quaternion& result,
        const Quaternion& orientation,
        const Vec3& angularVelocity,
        Real timeStep,
        Real tolerance = k_defaultTolerance) noexcept
    {
        return detail::tryIntegrateAngularVelocity<true>(result, orientation, angularVelocity, timeStep, tolerance);
    }

    /// Advances the orientation by a normalized Euler step using body-frame angular velocity.
    /// @param[out] result Updated unit orientation on success. Retains its previous value on failure.
    /// @param orientation Current local-to-world orientation.
    /// @param angularVelocity Body-frame angular velocity [rad/s].
    /// @param timeStep Integration interval [s].
    /// @param tolerance Absolute threshold on the updated quaternion norm.
    FUNDEM_MATH_HD inline bool tryIntegrateBodyAngularVelocity(
        Quaternion& result,
        const Quaternion& orientation,
        const Vec3& angularVelocity,
        Real timeStep,
        Real tolerance = k_defaultTolerance) noexcept
    {
        return detail::tryIntegrateAngularVelocity<false>(result, orientation, angularVelocity, timeStep, tolerance);
    }

    /// Compares individual quaternion components.
    FUNDEM_MATH_HD inline bool isNearlyEqual(
        const Quaternion& lhs,
        const Quaternion& rhs,
        Real absoluteTolerance = k_defaultTolerance,
        Real relativeTolerance = k_defaultTolerance) noexcept
    {
        return isNearlyEqual(lhs.w, rhs.w, absoluteTolerance, relativeTolerance) &&
               isNearlyEqual(lhs.x, rhs.x, absoluteTolerance, relativeTolerance) &&
               isNearlyEqual(lhs.y, rhs.y, absoluteTolerance, relativeTolerance) &&
               isNearlyEqual(lhs.z, rhs.z, absoluteTolerance, relativeTolerance);
    }

    /// Compares orientations up to normalization and the equivalent signs q and -q.
    FUNDEM_MATH_HD inline bool isSameRotation(
        Quaternion lhs,
        Quaternion rhs,
        Real tolerance = k_defaultTolerance) noexcept
    {
        if (!tryNormalize(lhs, tolerance) || !tryNormalize(rhs, tolerance))
        {
            return false;
        }
        return isNearlyEqual(lhs, rhs, tolerance, tolerance) || isNearlyEqual(lhs, -rhs, tolerance, tolerance);
    }
} // namespace fundem
