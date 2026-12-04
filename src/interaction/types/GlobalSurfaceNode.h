/// @file GlobalSurfaceNode.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"

namespace fundem
{
    /// Associates one shared geometry surface node with the level-set particle that instantiates it.
    class GlobalSurfaceNode
    {
    public:
        /// Returns the shared geometry surface-node row, or -1 when unassigned.
        FUNDEM_MATH_HD constexpr int geometrySurfaceNodeIndex() const noexcept
        {
            return geometrySurfaceNodeIndex_;
        }
        /// Returns the owning level-set particle row, or -1 when unassigned.
        FUNDEM_MATH_HD constexpr int ownerParticleIndex() const noexcept
        {
            return ownerParticleIndex_;
        }

        /// Sets the shared node and its owning particle together.
        /// @param geometrySurfaceNodeIndex Row in the combined geometry surface-node table.
        /// @param ownerParticleIndex Row in the level-set particle table.
        void setIndices(int geometrySurfaceNodeIndex, int ownerParticleIndex) noexcept;

        /// Computes the index of this assigned node within the owner's surface.
        /// @param surfaceNodeOffset First surface-node row of the owner's geometry.
        FUNDEM_MATH_HD constexpr int computeParticleSurfaceNodeIndex(int surfaceNodeOffset) const noexcept
        {
            return geometrySurfaceNodeIndex_ - surfaceNodeOffset;
        }

    private:
        int geometrySurfaceNodeIndex_{-1}; ///< Shared geometry surface-node row, or -1 when unassigned.
        int ownerParticleIndex_{-1};       ///< Owning level-set particle row, or -1 when unassigned.

    public:
        inline static constexpr auto k_geometrySurfaceNodeIndexMember = &GlobalSurfaceNode::geometrySurfaceNodeIndex_;
        using GeometrySurfaceNodeIndexField = MemberField<&k_geometrySurfaceNodeIndexMember>;
        inline static constexpr auto k_ownerParticleIndexMember = &GlobalSurfaceNode::ownerParticleIndex_;
        using OwnerParticleIndexField = MemberField<&k_ownerParticleIndexMember>;

        using Layout = DeviceLayout<GeometrySurfaceNodeIndexField, OwnerParticleIndexField>;
    };
} // namespace fundem
