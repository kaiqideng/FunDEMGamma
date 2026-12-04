/// @file PointMass.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"
#include "math/Vec3.h"

namespace fundem
{
    /// Translational state at the center of mass, expressed in world coordinates.
    class PointMass
    {
    public:
        /// Returns the center-of-mass position in world coordinates [m].
        constexpr const Vec3& position() const noexcept
        {
            return position_;
        }
        /// Returns the center-of-mass velocity in world coordinates [m/s].
        constexpr const Vec3& velocity() const noexcept
        {
            return velocity_;
        }
        /// Returns the accumulated force in world coordinates [N].
        constexpr const Vec3& force() const noexcept
        {
            return force_;
        }
        /// Returns the reciprocal mass. Zero represents infinite mass [1/kg].
        constexpr Real inverseMass() const noexcept
        {
            return inverseMass_;
        }

        /// Checks for finite position, velocity and force and a finite, nonnegative inverse mass.
        /// Zero inverse mass represents infinite mass.
        bool isValid() const noexcept;

        /// Replaces the center-of-mass position.
        /// @param position Center-of-mass position in world coordinates [m].
        constexpr void setPosition(const Vec3& position) noexcept
        {
            position_ = position;
        }
        /// Replaces the linear velocity.
        /// @param velocity Center-of-mass velocity in world coordinates [m/s].
        constexpr void setVelocity(const Vec3& velocity) noexcept
        {
            velocity_ = velocity;
        }
        /// Replaces the accumulated force.
        /// @param force New accumulated force in world coordinates [N].
        constexpr void setForce(const Vec3& force) noexcept
        {
            force_ = force;
        }
        /// Adds a contribution to the accumulated force.
        /// @param force Force contribution in world coordinates [N].
        constexpr void addForce(const Vec3& force) noexcept
        {
            force_ += force;
        }

        /// Stores the reciprocal of the supplied mass.
        /// @param mass Mass [kg].
        void setMass(Real mass) noexcept;

        /// Sets the inverse mass to zero.
        constexpr void setInfiniteMass() noexcept
        {
            inverseMass_ = 0;
        }

    private:
        Vec3 position_{Vec3::zero()}; ///< Center-of-mass position [m].
        Vec3 velocity_{Vec3::zero()}; ///< Linear velocity of the center of mass [m/s].
        Vec3 force_{Vec3::zero()};    ///< Accumulated world force [N].
        Real inverseMass_{0};         ///< Reciprocal mass, with zero denoting infinite mass [1/kg].

    public:
        inline static constexpr auto k_positionMember = &PointMass::position_;
        using PositionField = MemberField<&k_positionMember>;
        inline static constexpr auto k_velocityMember = &PointMass::velocity_;
        using VelocityField = MemberField<&k_velocityMember>;
        inline static constexpr auto k_forceMember = &PointMass::force_;
        using ForceField = MemberField<&k_forceMember>;
        inline static constexpr auto k_inverseMassMember = &PointMass::inverseMass_;
        using InverseMassField = MemberField<&k_inverseMassMember>;

        using Layout = DeviceLayout<PositionField, VelocityField, ForceField, InverseMassField>;
    };
} // namespace fundem
