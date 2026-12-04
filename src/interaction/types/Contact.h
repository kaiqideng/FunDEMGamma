/// @file Contact.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"
#include "math/Vec3.h"

namespace fundem
{
    /// Stores the ordered endpoints, contact geometry, force and normal elastic energy of one contact point.
    class Contact
    {
    public:
        /// Returns the row in the master particle table.
        constexpr int masterParticleIndex() const noexcept
        {
            return masterParticleIndex_;
        }
        /// Returns the row in the slave particle table.
        constexpr int slaveParticleIndex() const noexcept
        {
            return slaveParticleIndex_;
        }
        /// Returns the contact force applied to the master, in world coordinates [N].
        constexpr const Vec3& force() const noexcept
        {
            return force_;
        }
        /// Returns the world contact point [m].
        constexpr const Vec3& point() const noexcept
        {
            return point_;
        }
        /// Returns the unit world normal directed from slave to master.
        constexpr const Vec3& normal() const noexcept
        {
            return normal_;
        }
        /// Returns the normal penetration, positive in compression [m].
        FUNDEM_MATH_HD constexpr Real overlap() const noexcept
        {
            return overlap_;
        }
        /// Returns the effective mass for damping, area-weighted for nodal contacts [kg].
        constexpr Real effectiveMass() const noexcept
        {
            return effectiveMass_;
        }
        /// Returns the magnitude of the normal force [N].
        constexpr Real normalForceMagnitude() const noexcept
        {
            return normalForceMagnitude_;
        }
        /// Returns the stored normal spring energy [J].
        constexpr Real normalElasticEnergy() const noexcept
        {
            return normalElasticEnergy_;
        }

        /// Sets the ordered row indices in the master and slave particle tables.
        void setParticleIndices(int masterParticleIndex, int slaveParticleIndex) noexcept;
        /// Sets the contact force applied to the master, in world coordinates [N].
        void setForce(const Vec3& force) noexcept;
        /// Sets the world contact point [m].
        void setPoint(const Vec3& point) noexcept;
        /// Sets the unit world normal directed from slave to master.
        void setNormal(const Vec3& normal) noexcept;
        /// Sets the normal penetration, positive in compression [m].
        void setOverlap(Real overlap) noexcept;
        /// Sets the effective mass for damping, area-weighted for nodal contacts [kg].
        void setEffectiveMass(Real effectiveMass) noexcept;
        /// Sets the magnitude of the normal force [N].
        void setNormalForceMagnitude(Real normalForceMagnitude) noexcept;
        /// Sets the stored normal spring energy [J].
        void setNormalElasticEnergy(Real normalElasticEnergy) noexcept;

    private:
        int masterParticleIndex_{-1};  ///< Row in the master particle table.
        int slaveParticleIndex_{-1};   ///< Row in the slave particle table.
        Vec3 force_{0, 0, 0};          ///< Contact force applied to the master, in world coordinates [N].
        Vec3 point_{0, 0, 0};          ///< World contact point [m].
        Vec3 normal_{0, 0, 0};         ///< Unit world normal directed from slave to master.
        Real overlap_{0};              ///< Normal penetration, positive in compression [m].
        Real effectiveMass_{0};        ///< Effective mass for damping, area-weighted for nodal contacts [kg].
        Real normalForceMagnitude_{0}; ///< Magnitude of the normal force [N].
        Real normalElasticEnergy_{0};  ///< Stored normal spring energy [J].

    public:
        inline static constexpr auto k_masterParticleIndexMember = &Contact::masterParticleIndex_;
        using MasterParticleIndexField = MemberField<&k_masterParticleIndexMember>;
        inline static constexpr auto k_slaveParticleIndexMember = &Contact::slaveParticleIndex_;
        using SlaveParticleIndexField = MemberField<&k_slaveParticleIndexMember>;
        inline static constexpr auto k_forceMember = &Contact::force_;
        using ForceField = MemberField<&k_forceMember>;
        inline static constexpr auto k_pointMember = &Contact::point_;
        using PointField = MemberField<&k_pointMember>;
        inline static constexpr auto k_normalMember = &Contact::normal_;
        using NormalField = MemberField<&k_normalMember>;
        inline static constexpr auto k_overlapMember = &Contact::overlap_;
        using OverlapField = MemberField<&k_overlapMember>;
        inline static constexpr auto k_effectiveMassMember = &Contact::effectiveMass_;
        using EffectiveMassField = MemberField<&k_effectiveMassMember>;
        inline static constexpr auto k_normalForceMagnitudeMember = &Contact::normalForceMagnitude_;
        using NormalForceMagnitudeField = MemberField<&k_normalForceMagnitudeMember>;
        inline static constexpr auto k_normalElasticEnergyMember = &Contact::normalElasticEnergy_;
        using NormalElasticEnergyField = MemberField<&k_normalElasticEnergyMember>;

        using Layout = DeviceLayout<MasterParticleIndexField, SlaveParticleIndexField, ForceField, PointField,
                                    NormalField, OverlapField, EffectiveMassField,
                                    NormalForceMagnitudeField, NormalElasticEnergyField>;
    };
} // namespace fundem
