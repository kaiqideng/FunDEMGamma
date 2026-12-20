/// @file GridCell.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"

#include <cstdint>

namespace fundem
{
    /// Identifies a spatial grid cell and its contiguous range of sorted particle rows.
    class GridCell
    {
    public:
        /// Returns the cell hash within its grid level, or -1 when unassigned.
        FUNDEM_MATH_HD constexpr std::int64_t cellHash() const noexcept
        {
            return cellHash_;
        }
        /// Returns the inclusive sorted row, or -1 when unassigned.
        FUNDEM_MATH_HD constexpr int sortedParticleRowBegin() const noexcept
        {
            return sortedParticleRowBegin_;
        }
        /// Returns the exclusive sorted row, or -1 when unassigned.
        FUNDEM_MATH_HD constexpr int sortedParticleRowEnd() const noexcept
        {
            return sortedParticleRowEnd_;
        }

        /// Sets the linear cell index within its grid level.
        void setCellHash(std::int64_t spatialCellHash) noexcept;
        /// Sets the first sorted particle row in this cell.
        void setSortedParticleRowBegin(int sortedParticleRowBegin) noexcept;
        /// Sets the one past the last sorted particle row in this cell.
        void setSortedParticleRowEnd(int sortedParticleRowEnd) noexcept;

    private:
        std::int64_t cellHash_{-1};      ///< Cell hash within its grid level, or -1 when unassigned.
        int sortedParticleRowBegin_{-1}; ///< Inclusive sorted row, or -1 when unassigned.
        int sortedParticleRowEnd_{-1};   ///< Exclusive sorted row, or -1 when unassigned.

    public:
        inline static constexpr auto k_cellHashMember = &GridCell::cellHash_;
        using CellHashField = MemberField<&k_cellHashMember>;
        inline static constexpr auto k_sortedParticleRowBeginMember = &GridCell::sortedParticleRowBegin_;
        using SortedParticleRowBeginField = MemberField<&k_sortedParticleRowBeginMember>;
        inline static constexpr auto k_sortedParticleRowEndMember = &GridCell::sortedParticleRowEnd_;
        using SortedParticleRowEndField = MemberField<&k_sortedParticleRowEndMember>;

        using Layout = DeviceLayout<CellHashField, SortedParticleRowBeginField, SortedParticleRowEndField>;
    };
} // namespace fundem
