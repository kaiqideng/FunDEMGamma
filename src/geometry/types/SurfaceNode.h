/// @file SurfaceNode.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"
#include "math/Vec3.h"

namespace fundem
{
    /// One contact sampling point and the surface area it represents.
    class SurfaceNode
    {
    public:
        /// Returns the sampling position in the geometry frame [m].
        FUNDEM_MATH_HD constexpr const Vec3& localPosition() const noexcept
        {
            return localPosition_;
        }
        /// Returns the surface patch area represented by this node [m²].
        FUNDEM_MATH_HD constexpr Real area() const noexcept
        {
            return area_;
        }

        /// Moves the sampling point in the geometry frame.
        /// @param localPosition Sampling position in the geometry frame [m].
        void setLocalPosition(const Vec3& localPosition) noexcept;

        /// Sets the surface area represented by this node.
        /// @param area Surface area represented by this node [m²].
        void setArea(Real area) noexcept;

        /// Checks the local position and the assigned nodal area.
        bool isValid() const noexcept;

    private:
        Vec3 localPosition_{};  ///< Contact sampling point in the geometry frame [m].
        Real area_{};           ///< Surface area represented by this node [m²].

    public:
        inline static constexpr auto k_localPositionMember = &SurfaceNode::localPosition_;
        using LocalPositionField = MemberField<&k_localPositionMember>;
        inline static constexpr auto k_areaMember = &SurfaceNode::area_;
        using AreaField = MemberField<&k_areaMember>;

        using Layout = DeviceLayout<LocalPositionField, AreaField>;
    };
} // namespace fundem
