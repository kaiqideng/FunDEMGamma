/// @file SurfaceTriangle.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"

namespace fundem
{
    /// Oriented connectivity between three surface nodes of one geometry.
    class SurfaceTriangle
    {
    public:
        using NodeIndices = int[3];

        /// Returns the three local node indices in winding order.
        FUNDEM_MATH_HD constexpr const NodeIndices& nodeIndices() const noexcept
        {
            return nodeIndices_;
        }

        /// Sets all three local node indices together in the supplied winding order.
        /// @param nodeIndices Local surface-node indices.
        void setNodeIndices(const NodeIndices& nodeIndices) noexcept;

        /// Checks that the three stored indices are nonnegative and distinct.
        bool isValid() const noexcept;

    private:
        NodeIndices nodeIndices_{-1, -1, -1};  ///< Local surface-node indices in winding order.

    public:
        inline static constexpr auto k_nodeIndicesMember = &SurfaceTriangle::nodeIndices_;
        using NodeIndicesField = MemberField<&k_nodeIndicesMember>;

        using Layout = DeviceLayout<NodeIndicesField>;
    };
} // namespace fundem
