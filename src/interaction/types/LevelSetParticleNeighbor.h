/// @file LevelSetParticleNeighbor.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"

namespace fundem
{
    /// Stores a candidate neighbor of a master level-set particle during the current search.
    class LevelSetParticleNeighbor
    {
    public:
        /// Returns the candidate level-set particle row, or -1 when unassigned.
        FUNDEM_MATH_HD constexpr int neighborParticleIndex() const noexcept
        {
            return neighborParticleIndex_;
        }
        /// Returns the touching and penetrating area for this pair [m²].
        FUNDEM_MATH_HD constexpr Real totalContactArea() const noexcept
        {
            return totalContactArea_;
        }
        /// Returns the area used to distribute the pair effective mass among penetrating nodes [m²].
        FUNDEM_MATH_HD constexpr Real totalPenetratingNodeArea() const noexcept
        {
            return totalPenetratingNodeArea_;
        }

        /// Sets the candidate neighbor's row in the level-set particle table.
        void setNeighborParticleIndex(int neighborParticleIndex) noexcept;
        /// Sets the sum of the touching and penetrating master nodes' areas [m²].
        void setTotalContactArea(Real totalContactArea) noexcept;
        /// Sets the sum of the positively overlapping master nodes' areas [m²].
        void setTotalPenetratingNodeArea(Real totalPenetratingNodeArea) noexcept;

    private:
        int neighborParticleIndex_{-1}; ///< Candidate level-set particle row, or -1 when unassigned.
        Real totalContactArea_{0};       ///< Touching and penetrating area for this pair [m²].
        Real totalPenetratingNodeArea_{0}; ///< Area used to distribute the pair effective mass among penetrating nodes [m²].

    public:
        inline static constexpr auto k_neighborParticleIndexMember = &LevelSetParticleNeighbor::neighborParticleIndex_;
        using NeighborParticleIndexField = MemberField<&k_neighborParticleIndexMember>;
        inline static constexpr auto k_totalContactAreaMember = &LevelSetParticleNeighbor::totalContactArea_;
        using TotalContactAreaField = MemberField<&k_totalContactAreaMember>;

        inline static constexpr auto k_totalPenetratingNodeAreaMember = &LevelSetParticleNeighbor::totalPenetratingNodeArea_;
        using TotalPenetratingNodeAreaField = MemberField<&k_totalPenetratingNodeAreaMember>;

        using Layout = DeviceLayout<NeighborParticleIndexField, TotalContactAreaField, TotalPenetratingNodeAreaField>;
    };
} // namespace fundem
