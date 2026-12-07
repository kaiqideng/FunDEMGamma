/// @file SPHWallParticle.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"
#include "math/Vec3.h"

#include <cstddef>

namespace fundem
{
    /// Represents a positive solid volume carried by one rigid wall owner.
    class SPHWallParticle
    {
    public:
        /// Creates an empty row for storage allocation.
        SPHWallParticle() = default;

        /// Initializes a wall sample in the geometry frame and gives it the identity world pose.
        /// @param localPosition Solid volume centroid in the owner's geometry frame [m].
        /// @param localNormal Representative unit outward normal in the geometry frame.
        /// @param volume Portion of solid volume represented by this sample [m³].
        /// @param ownerIndex Index identifying the rigid owner.
        SPHWallParticle(const Vec3& localPosition, const Vec3& localNormal, Real volume,
                        std::size_t ownerIndex) noexcept;

        /// Returns the volume centroid in the owner's geometry frame [m].
        FUNDEM_MATH_HD constexpr const Vec3& localPosition() const noexcept
        {
            return localPosition_;
        }

        /// Returns the representative unit outward normal in the geometry frame.
        FUNDEM_MATH_HD constexpr const Vec3& localNormal() const noexcept
        {
            return localNormal_;
        }

        /// Returns the current volume centroid in world coordinates [m].
        FUNDEM_MATH_HD constexpr const Vec3& position() const noexcept
        {
            return position_;
        }

        /// Returns the representative outward normal in world coordinates.
        FUNDEM_MATH_HD constexpr const Vec3& normal() const noexcept
        {
            return normal_;
        }

        /// Returns the wall sample velocity in world coordinates [m/s].
        FUNDEM_MATH_HD constexpr const Vec3& velocity() const noexcept
        {
            return velocity_;
        }

        /// Returns the wall sample acceleration in world coordinates [m/s²].
        FUNDEM_MATH_HD constexpr const Vec3& acceleration() const noexcept
        {
            return acceleration_;
        }

        /// Returns the solid volume represented by this wall sample [m³].
        FUNDEM_MATH_HD constexpr Real volume() const noexcept
        {
            return volume_;
        }

        /// Returns the index identifying the rigid owner.
        FUNDEM_MATH_HD constexpr std::size_t ownerIndex() const noexcept
        {
            return ownerIndex_;
        }

        /// Replaces the world-frame state while preserving the local quadrature.
        /// @param position World volume centroid [m].
        /// @param normal World unit outward normal.
        /// @param velocity World velocity at the volume centroid [m/s].
        /// @param acceleration World acceleration at the volume centroid [m/s²].
        void setKinematics(const Vec3& position, const Vec3& normal, const Vec3& velocity,
                           const Vec3& acceleration) noexcept;

        /// Checks finite state, unit normals and strictly positive volume.
        bool isValid() const noexcept;

    private:
        Vec3 localPosition_{};     ///< Body-local centroid [m].
        Vec3 localNormal_{};       ///< Body-local outward normal.
        Vec3 position_{};          ///< World centroid [m].
        Vec3 normal_{};            ///< World outward normal.
        Vec3 velocity_{};          ///< World point velocity [m/s].
        Vec3 acceleration_{};      ///< World point acceleration [m/s²].
        Real volume_{};            ///< Positive solid volume [m³].
        std::size_t ownerIndex_{}; ///< Rigid owner index.

    public:
        inline static constexpr auto k_localPositionMember = &SPHWallParticle::localPosition_;
        using LocalPositionField = MemberField<&k_localPositionMember>;
        inline static constexpr auto k_localNormalMember = &SPHWallParticle::localNormal_;
        using LocalNormalField = MemberField<&k_localNormalMember>;
        inline static constexpr auto k_positionMember = &SPHWallParticle::position_;
        using PositionField = MemberField<&k_positionMember>;
        inline static constexpr auto k_normalMember = &SPHWallParticle::normal_;
        using NormalField = MemberField<&k_normalMember>;
        inline static constexpr auto k_velocityMember = &SPHWallParticle::velocity_;
        using VelocityField = MemberField<&k_velocityMember>;
        inline static constexpr auto k_accelerationMember = &SPHWallParticle::acceleration_;
        using AccelerationField = MemberField<&k_accelerationMember>;
        inline static constexpr auto k_volumeMember = &SPHWallParticle::volume_;
        using VolumeField = MemberField<&k_volumeMember>;
        inline static constexpr auto k_ownerIndexMember = &SPHWallParticle::ownerIndex_;
        using OwnerIndexField = MemberField<&k_ownerIndexMember>;

        using Layout = DeviceLayout<LocalPositionField, LocalNormalField, PositionField, NormalField, VelocityField,
                                    AccelerationField, VolumeField, OwnerIndexField>;
    };
} // namespace fundem
