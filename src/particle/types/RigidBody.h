/// @file RigidBody.h
#pragma once

#include "PointMass.h"
#include "data/DeviceLayout.h"
#include "math/Constants.h"
#include "math/Mat3.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"

namespace fundem
{
    /// Adds rotational motion and body-frame mass properties to a point mass.
    class RigidBody : public PointMass
    {
    public:

        /// Returns the unit rotation from the body frame to the world frame.
        constexpr const Quaternion& orientation() const noexcept
        {
            return orientation_;
        }
        /// Returns the angular velocity in world coordinates [rad/s].
        constexpr const Vec3& angularVelocity() const noexcept
        {
            return angularVelocity_;
        }
        /// Returns the accumulated world torque about the center of mass [N·m].
        constexpr const Vec3& torque() const noexcept
        {
            return torque_;
        }
        /// Returns the centroidal inertia tensor in body coordinates [kg·m²].
        constexpr const Mat3& inertiaTensor() const noexcept
        {
            return inertiaTensor_;
        }
        /// Returns the inverse centroidal inertia tensor in body coordinates [1/(kg·m²)].
        constexpr const Mat3& inverseInertiaTensor() const noexcept
        {
            return inverseInertiaTensor_;
        }

        /// Checks translation, unit orientation, finite rotational motion and matching inertia tensors.
        /// Infinite mass requires both tensors to be zero.
        bool isValid() const noexcept;

        /// Stores the supplied orientation, normalizing it when a unit quaternion can be computed.
        void setOrientation(const Quaternion& orientation) noexcept;
        /// Replaces the angular velocity.
        /// @param angularVelocity Angular velocity in world coordinates [rad/s].
        constexpr void setAngularVelocity(const Vec3& angularVelocity) noexcept
        {
            angularVelocity_ = angularVelocity;
        }
        /// Replaces the accumulated torque.
        /// @param torque New accumulated torque about the center of mass in world coordinates [N·m].
        constexpr void setTorque(const Vec3& torque) noexcept
        {
            torque_ = torque;
        }
        /// Adds a contribution to the accumulated torque.
        /// @param torque Torque contribution about the center of mass in world coordinates [N·m].
        constexpr void addTorque(const Vec3& torque) noexcept
        {
            torque_ += torque;
        }

        /// Stores the mass and centroidal inertia together with the calculated inverse tensor.
        /// The inverse tensor is zero when the numerical inversion fails.
        /// @param inertiaTensor Centroidal inertia in body coordinates [kg·m²].
        /// @param mass Mass [kg].
        void setMassAndInertia(const Mat3& inertiaTensor, Real mass) noexcept;
        /// Sets zero inverse mass and clears the rotational mass properties.
        void setInfiniteMass() noexcept;

    private:
        using PointMass::setMass;

        Quaternion orientation_{Quaternion::identity()}; ///< Unit rotation from body coordinates to world coordinates.
        Vec3 angularVelocity_{Vec3::zero()};             ///< World angular velocity [rad/s].
        Vec3 torque_{Vec3::zero()};                      ///< Net world torque about the center of mass [N·m].
        Mat3 inertiaTensor_{Mat3::zero()};               ///< Body-frame centroidal inertia [kg·m²].
        Mat3 inverseInertiaTensor_{Mat3::zero()};        ///< Inverse body-frame centroidal inertia [1/(kg·m²)].

    public:
        inline static constexpr auto k_orientationMember = &RigidBody::orientation_;
        using OrientationField = MemberField<&k_orientationMember>;
        inline static constexpr auto k_angularVelocityMember = &RigidBody::angularVelocity_;
        using AngularVelocityField = MemberField<&k_angularVelocityMember>;
        inline static constexpr auto k_torqueMember = &RigidBody::torque_;
        using TorqueField = MemberField<&k_torqueMember>;
        inline static constexpr auto k_inertiaTensorMember = &RigidBody::inertiaTensor_;
        using InertiaTensorField = MemberField<&k_inertiaTensorMember>;
        inline static constexpr auto k_inverseInertiaTensorMember = &RigidBody::inverseInertiaTensor_;
        using InverseInertiaTensorField = MemberField<&k_inverseInertiaTensorMember>;

        using Layout = PointMass::Layout::Append<OrientationField, AngularVelocityField, TorqueField,
                                                 InertiaTensorField, InverseInertiaTensorField>;
    };
} // namespace fundem
