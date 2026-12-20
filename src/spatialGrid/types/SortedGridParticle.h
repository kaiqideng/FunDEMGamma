/// @file SortedGridParticle.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"

#include <cstdint>

namespace fundem
{
    /// Maps a particle sorted by cell hash to its original particle storage row.
    class SortedGridParticle
    {
    public:
        /// Returns the cell hash within its grid level, or -1 when unassigned.
        FUNDEM_MATH_HD constexpr std::int64_t cellHash() const noexcept
        {
            return cellHash_;
        }
        /// Returns the original particle storage row, or -1 when unassigned.
        FUNDEM_MATH_HD constexpr int particleIndex() const noexcept
        {
            return particleIndex_;
        }

        /// Sets the linear index of the cell containing this particle within its grid level.
        void setCellHash(std::int64_t spatialCellHash) noexcept;
        /// Sets the original particle storage row before sorting by cell hash.
        void setParticleIndex(int particleIndex) noexcept;

    private:
        std::int64_t cellHash_{-1}; ///< Cell hash within its grid level, or -1 when unassigned.
        int particleIndex_{-1};     ///< Original particle storage row, or -1 when unassigned.

    public:
        inline static constexpr auto k_cellHashMember = &SortedGridParticle::cellHash_;
        using CellHashField = MemberField<&k_cellHashMember>;
        inline static constexpr auto k_particleIndexMember = &SortedGridParticle::particleIndex_;
        using ParticleIndexField = MemberField<&k_particleIndexMember>;

        using Layout = DeviceLayout<CellHashField, ParticleIndexField>;
    };
} // namespace fundem
