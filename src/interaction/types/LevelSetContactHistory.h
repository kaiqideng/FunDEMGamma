/// @file LevelSetContactHistory.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"
#include "math/Vec3.h"

namespace fundem
{
    class LevelSetContact;

    /// Carries the spring state of a nodal level-set contact from one time step to the next.
    class LevelSetContactHistory
    {
    public:
        /// Returns the slave row in this batch's particle table, or -1 when unassigned.
        FUNDEM_MATH_HD constexpr int slaveParticleIndex() const noexcept
        {
            return slaveParticleIndex_;
        }
        /// Returns the previous tangential spring displacement [m].
        FUNDEM_MATH_HD constexpr const Vec3& tangentialSpringDeformation() const noexcept
        {
            return tangentialSpringDeformation_;
        }

        /// Sets the slave row in this batch's particle table, or -1 when unassigned.
        void setSlaveParticleIndex(int slaveParticleIndex) noexcept;
        /// Sets the previous tangential spring displacement [m].
        void setTangentialSpringDeformation(const Vec3& tangentialSpringDeformation) noexcept;

        /// Copies the ordered contact's slave index and spring displacements at the end of a step.
        void capture(const LevelSetContact& contact) noexcept;

        /// Restores spring displacements after the caller selects the matching global surface node's history range.
        /// @param[in,out] contact Rebuilt contact in the same pair batch and endpoint order.
        /// @return True on a slave match. On a miss, the contact retains its current state.
        bool tryRestore(LevelSetContact& contact) const noexcept;

    private:
        int slaveParticleIndex_{-1};                ///< Slave row in this batch's particle table, or -1 when unassigned.
        Vec3 tangentialSpringDeformation_{0, 0, 0}; ///< Previous tangential spring displacement [m].

    public:
        inline static constexpr auto k_slaveParticleIndexMember = &LevelSetContactHistory::slaveParticleIndex_;
        using SlaveParticleIndexField = MemberField<&k_slaveParticleIndexMember>;
        inline static constexpr auto k_tangentialSpringDeformationMember = &LevelSetContactHistory::tangentialSpringDeformation_;
        using TangentialSpringDeformationField = MemberField<&k_tangentialSpringDeformationMember>;

        using Layout = DeviceLayout<SlaveParticleIndexField, TangentialSpringDeformationField>;
    };
} // namespace fundem
