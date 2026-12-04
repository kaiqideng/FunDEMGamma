/// @file SignedDistance.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"

namespace fundem
{
    /// Signed distance sampled at one level-set grid node.
    class SignedDistance
    {
    public:
        /// Returns the signed distance at the grid node [m].
        FUNDEM_MATH_HD constexpr Real value() const noexcept
        {
            return value_;
        }

        /// Sets the signed distance at the grid node.
        /// @param value Signed distance, with zero on the surface [m].
        void setValue(Real value) noexcept;

        /// Checks that the stored distance is finite.
        bool isValid() const noexcept;

    private:
        Real value_{};  ///< Signed distance at the node [m].

    public:
        inline static constexpr auto k_valueMember = &SignedDistance::value_;
        using ValueField = MemberField<&k_valueMember>;

        using Layout = DeviceLayout<ValueField>;
    };
} // namespace fundem
