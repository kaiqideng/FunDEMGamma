/// @file ContactHistoryRange.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"

namespace fundem
{
    /// Marks the end of one owner's contact history from the previous time step.
    class ContactHistoryRange
    {
    public:
        /// Returns the history starts at the preceding row's end, or at zero for the first row.
        FUNDEM_MATH_HD constexpr int endOffset() const noexcept
        {
            return endOffset_;
        }

        /// Sets the one-past-the-end offset in the previous step's contact history table.
        void setEndOffset(int endOffset) noexcept;

    private:
        int endOffset_{0}; ///< History starts at the preceding row's end, or at zero for the first row.

    public:
        inline static constexpr auto k_endOffsetMember = &ContactHistoryRange::endOffset_;
        using EndOffsetField = MemberField<&k_endOffsetMember>;

        using Layout = DeviceLayout<EndOffsetField>;
    };
} // namespace fundem
