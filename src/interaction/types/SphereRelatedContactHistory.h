/// @file SphereRelatedContactHistory.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"
#include "math/Vec3.h"

namespace fundem
{
    class SphereRelatedContact;

    /// Carries the spring state of a sphere-related contact from one time step to the next.
    class SphereRelatedContactHistory
    {
    public:
        /// Returns the slave row in this batch's particle table, or -1 when unassigned.
        FUNDEM_MATH_HD constexpr int slaveParticleIndex() const noexcept
        {
            return slaveParticleIndex_;
        }
        /// Returns the previous sliding spring displacement [m].
        FUNDEM_MATH_HD constexpr const Vec3& slidingSpringDeformation() const noexcept
        {
            return slidingSpringDeformation_;
        }
        /// Returns the previous rolling spring displacement [m].
        FUNDEM_MATH_HD constexpr const Vec3& rollingSpringDeformation() const noexcept
        {
            return rollingSpringDeformation_;
        }
        /// Returns the previous torsional spring displacement [m].
        FUNDEM_MATH_HD constexpr const Vec3& torsionalSpringDeformation() const noexcept
        {
            return torsionalSpringDeformation_;
        }

        /// Returns the unit normal of the contact whose spring state was captured.
        FUNDEM_MATH_HD constexpr const Vec3& normal() const noexcept
        {
            return normal_;
        }

        /// Sets the slave row in this batch's particle table, or -1 when unassigned.
        void setSlaveParticleIndex(int slaveParticleIndex) noexcept;
        /// Sets the previous sliding spring displacement [m].
        void setSlidingSpringDeformation(const Vec3& slidingSpringDeformation) noexcept;
        /// Sets the previous rolling spring displacement [m].
        void setRollingSpringDeformation(const Vec3& rollingSpringDeformation) noexcept;
        /// Sets the previous torsional spring displacement [m].
        void setTorsionalSpringDeformation(const Vec3& torsionalSpringDeformation) noexcept;
        /// Sets the unit normal used to recover the signed previous torsional displacement.
        void setNormal(const Vec3& normal) noexcept;

        /// Copies the previous contact normal, slave index and spring displacements.
        void capture(const SphereRelatedContact& contact) noexcept;

        /// Restores the springs of a matching contact and carries signed torsion onto the new normal.
        /// @param[in,out] contact Rebuilt contact in the same pair batch and endpoint order.
        /// @return True on a slave match. On a miss, the contact retains its current state.
        bool tryRestore(SphereRelatedContact& contact) const noexcept;

    private:
        int slaveParticleIndex_{-1};               ///< Slave row in this batch's particle table, or -1 when unassigned.
        Vec3 slidingSpringDeformation_{0, 0, 0};   ///< Previous sliding spring displacement [m].
        Vec3 rollingSpringDeformation_{0, 0, 0};   ///< Previous rolling spring displacement [m].
        Vec3 torsionalSpringDeformation_{0, 0, 0}; ///< Previous torsional spring displacement [m].
        Vec3 normal_{0, 0, 0};                     ///< Previous contact's unit world normal.

    public:
        inline static constexpr auto k_slaveParticleIndexMember = &SphereRelatedContactHistory::slaveParticleIndex_;
        using SlaveParticleIndexField = MemberField<&k_slaveParticleIndexMember>;
        inline static constexpr auto k_slidingSpringDeformationMember = &SphereRelatedContactHistory::slidingSpringDeformation_;
        using SlidingSpringDeformationField = MemberField<&k_slidingSpringDeformationMember>;
        inline static constexpr auto k_rollingSpringDeformationMember = &SphereRelatedContactHistory::rollingSpringDeformation_;
        using RollingSpringDeformationField = MemberField<&k_rollingSpringDeformationMember>;
        inline static constexpr auto k_torsionalSpringDeformationMember = &SphereRelatedContactHistory::torsionalSpringDeformation_;
        using TorsionalSpringDeformationField = MemberField<&k_torsionalSpringDeformationMember>;
        inline static constexpr auto k_normalMember = &SphereRelatedContactHistory::normal_;
        using NormalField = MemberField<&k_normalMember>;

        using Layout = DeviceLayout<SlaveParticleIndexField, SlidingSpringDeformationField,
                                    RollingSpringDeformationField, TorsionalSpringDeformationField, NormalField>;
    };
} // namespace fundem
