/// @file motionFunction.h
#pragma once

#include "math/Constants.h"
#include "math/Mat3.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"

namespace fundem
{
    /// Advances world velocity under force and gravity. Infinite mass keeps its prescribed velocity.
    /// @param[in,out] velocity World velocity at the start and end of the step [m/s].
    FUNDEM_MATH_HD inline void integrateLinearVelocity(
        Vec3& velocity,
        const Vec3& force,
        const Vec3& gravity,
        Real inverseMass,
        Real timeStep) noexcept
    {
        if (inverseMass == 0)
        {
            return;
        }
        velocity += (force * inverseMass + gravity) * timeStep;
    }

    /// Advances the center of mass with its current world velocity.
    /// @param[in,out] position Center of mass in world coordinates [m].
    FUNDEM_MATH_HD inline void integratePosition(Vec3& position, const Vec3& velocity, Real timeStep) noexcept
    {
        position += velocity * timeStep;
    }

    /// Applies a torque kick at fixed orientation, adding only the external torque to world angular momentum.
    /// @param[in,out] angularVelocity Angular velocity in world coordinates [rad/s].
    FUNDEM_MATH_HD inline void integrateAngularVelocity(
        Vec3& angularVelocity,
        const Vec3& torque,
        const Quaternion& orientation,
        const Mat3& bodyInertia,
        const Mat3& inverseBodyInertia,
        Real timeStep) noexcept
    {
        if (bodyInertia == Mat3::diagonal(Vec3(bodyInertia(0, 0))))
        {
            // Isotropic inertia is the same in world and body coordinates.
            angularVelocity += (inverseBodyInertia(0, 0) * torque) * timeStep;
            return;
        }
        const Vec3 bodyTorque = inverseRotateUnit(orientation, torque);
        angularVelocity += rotateUnit(orientation, inverseBodyInertia * bodyTorque) * timeStep;
    }

    /// Advances the body-to-world orientation by a normalized Euler step using world angular velocity.
    /// @param[in,out] orientation Unit quaternion from the body frame to the world frame.
    FUNDEM_MATH_HD inline void integrateOrientation(
        Quaternion& orientation,
        const Vec3& angularVelocity,
        Real timeStep) noexcept
    {
        // A zero interval preserves the stored quaternion exactly, including its rounding.
        if (timeStep == 0)
        {
            return;
        }
        const Quaternion angularVelocityQuaternion{0, angularVelocity.x, angularVelocity.y, angularVelocity.z};
        orientation += (0.5 * timeStep) * (angularVelocityQuaternion * orientation);
        // RigidBody::isValid() requires a unit orientation. Its orthogonal Euler increment keeps the norm nonzero.
        orientation /= norm(orientation);
    }

    /// Advances rigid body orientation with midpoint angular velocity at constant world angular momentum.
    /// @param[in,out] orientation Unit body-to-world orientation at the beginning and end of the drift.
    /// @param[in,out] angularVelocity World angular velocity at the beginning and end of the drift [rad/s].
    FUNDEM_MATH_HD inline void integrateOrientation(
        Quaternion& orientation,
        Vec3& angularVelocity,
        const Mat3& bodyInertia,
        const Mat3& inverseBodyInertia,
        Real timeStep) noexcept
    {
        if (timeStep == 0)
        {
            return;
        }
        if (bodyInertia == Mat3::diagonal(Vec3(bodyInertia(0, 0))))
        {
            // Isotropic inertia and prescribed rotation drift at constant angular velocity.
            integrateOrientation(orientation, angularVelocity, timeStep);
            return;
        }

        const Vec3 worldAngularMomentum =
            rotateUnit(orientation, bodyInertia * inverseRotateUnit(orientation, angularVelocity));
        Quaternion midpointOrientation = orientation;
        integrateOrientation(midpointOrientation, angularVelocity, 0.5 * timeStep);
        const Vec3 midpointAngularVelocity = rotateUnit(
            midpointOrientation, inverseBodyInertia * inverseRotateUnit(midpointOrientation, worldAngularMomentum));
        integrateOrientation(orientation, midpointAngularVelocity, timeStep);
        angularVelocity =
            rotateUnit(orientation, inverseBodyInertia * inverseRotateUnit(orientation, worldAngularMomentum));
    }
} // namespace fundem
