/// @file SphereRelatedContact.h
#pragma once

#include "Contact.h"
#include "data/DeviceLayout.h"
#include "math/Constants.h"
#include "math/Vec3.h"

namespace fundem
{
    /// Stores the direct contact torque, effective radius and frictional spring state for a contact involving a sphere.
    class SphereRelatedContact : public Contact
    {
    public:
        /// Returns the estimated contact area for the current effective radius and overlap [m²].
        FUNDEM_MATH_HD constexpr Real area() const noexcept
        {
            return computeArea(effectiveRadius_, overlap());
        }

        /// Estimates contact area [m²] from the same fields used by the host record and device layout.
        /// @param effectiveRadius Reduced radius for two spheres, or the sphere radius for a sphere-level-set pair [m].
        /// @param overlap Normal penetration [m]. Touching or separated surfaces give zero area.
        FUNDEM_MATH_HD static constexpr Real computeArea(Real effectiveRadius, Real overlap) noexcept
        {
            return effectiveRadius > 0 && overlap > 0 ? k_pi * (effectiveRadius * overlap) : 0;
        }

        /// Returns the direct rolling and torsional torque on the master, in world coordinates [N·m].
        constexpr const Vec3& torque() const noexcept
        {
            return torque_;
        }
        /// Returns the physical radius used by the rotational contact law [m].
        constexpr Real effectiveRadius() const noexcept
        {
            return effectiveRadius_;
        }
        /// Returns the stored sliding spring energy [J].
        constexpr Real slidingElasticEnergy() const noexcept
        {
            return slidingElasticEnergy_;
        }
        /// Returns the stored rolling spring energy [J].
        constexpr Real rollingElasticEnergy() const noexcept
        {
            return rollingElasticEnergy_;
        }
        /// Returns the stored torsional spring energy [J].
        constexpr Real torsionalElasticEnergy() const noexcept
        {
            return torsionalElasticEnergy_;
        }
        /// Returns the tangential spring displacement [m].
        constexpr const Vec3& slidingSpringDeformation() const noexcept
        {
            return slidingSpringDeformation_;
        }
        /// Returns the rolling displacement scaled by the effective radius [m].
        constexpr const Vec3& rollingSpringDeformation() const noexcept
        {
            return rollingSpringDeformation_;
        }
        /// Returns the torsional displacement scaled by twice the effective radius [m].
        constexpr const Vec3& torsionalSpringDeformation() const noexcept
        {
            return torsionalSpringDeformation_;
        }

        /// Sets the direct rolling and torsional torque on the master, in world coordinates [N·m].
        void setTorque(const Vec3& torque) noexcept;
        /// Sets the physical radius used by the rotational contact law [m].
        void setEffectiveRadius(Real effectiveRadius) noexcept;
        /// Sets the stored sliding spring energy [J].
        void setSlidingElasticEnergy(Real slidingElasticEnergy) noexcept;
        /// Sets the stored rolling spring energy [J].
        void setRollingElasticEnergy(Real rollingElasticEnergy) noexcept;
        /// Sets the stored torsional spring energy [J].
        void setTorsionalElasticEnergy(Real torsionalElasticEnergy) noexcept;
        /// Sets the tangential spring displacement [m].
        void setSlidingSpringDeformation(const Vec3& slidingSpringDeformation) noexcept;
        /// Sets the rolling displacement scaled by the effective radius [m].
        void setRollingSpringDeformation(const Vec3& rollingSpringDeformation) noexcept;
        /// Sets the torsional displacement scaled by twice the effective radius [m].
        void setTorsionalSpringDeformation(const Vec3& torsionalSpringDeformation) noexcept;

    private:
        Vec3 torque_{0, 0, 0};                     ///< Direct rolling and torsional torque on the master, in world coordinates [N·m].
        Real effectiveRadius_{0};                  ///< Physical radius used by the rotational contact law [m].
        Real slidingElasticEnergy_{0};             ///< Stored sliding spring energy [J].
        Real rollingElasticEnergy_{0};             ///< Stored rolling spring energy [J].
        Real torsionalElasticEnergy_{0};           ///< Stored torsional spring energy [J].
        Vec3 slidingSpringDeformation_{0, 0, 0};   ///< Tangential spring displacement [m].
        Vec3 rollingSpringDeformation_{0, 0, 0};   ///< Rolling displacement scaled by the effective radius [m].
        Vec3 torsionalSpringDeformation_{0, 0, 0}; ///< Torsional displacement scaled by twice the effective radius [m].

    public:
        inline static constexpr auto k_torqueMember = &SphereRelatedContact::torque_;
        using TorqueField = MemberField<&k_torqueMember>;
        inline static constexpr auto k_effectiveRadiusMember = &SphereRelatedContact::effectiveRadius_;
        using EffectiveRadiusField = MemberField<&k_effectiveRadiusMember>;
        inline static constexpr auto k_slidingElasticEnergyMember = &SphereRelatedContact::slidingElasticEnergy_;
        using SlidingElasticEnergyField = MemberField<&k_slidingElasticEnergyMember>;
        inline static constexpr auto k_rollingElasticEnergyMember = &SphereRelatedContact::rollingElasticEnergy_;
        using RollingElasticEnergyField = MemberField<&k_rollingElasticEnergyMember>;
        inline static constexpr auto k_torsionalElasticEnergyMember = &SphereRelatedContact::torsionalElasticEnergy_;
        using TorsionalElasticEnergyField = MemberField<&k_torsionalElasticEnergyMember>;
        inline static constexpr auto k_slidingSpringDeformationMember = &SphereRelatedContact::slidingSpringDeformation_;
        using SlidingSpringDeformationField = MemberField<&k_slidingSpringDeformationMember>;
        inline static constexpr auto k_rollingSpringDeformationMember = &SphereRelatedContact::rollingSpringDeformation_;
        using RollingSpringDeformationField = MemberField<&k_rollingSpringDeformationMember>;
        inline static constexpr auto k_torsionalSpringDeformationMember = &SphereRelatedContact::torsionalSpringDeformation_;
        using TorsionalSpringDeformationField = MemberField<&k_torsionalSpringDeformationMember>;

        using Layout = Contact::Layout::Append<TorqueField, EffectiveRadiusField, SlidingElasticEnergyField,
                                               RollingElasticEnergyField, TorsionalElasticEnergyField,
                                               SlidingSpringDeformationField, RollingSpringDeformationField,
                                               TorsionalSpringDeformationField>;
    };
} // namespace fundem
