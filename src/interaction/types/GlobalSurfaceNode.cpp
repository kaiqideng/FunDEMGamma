/// @file GlobalSurfaceNode.cpp
#include "GlobalSurfaceNode.h"

namespace fundem
{
    void GlobalSurfaceNode::setIndices(int geometrySurfaceNodeIndex, int ownerParticleIndex) noexcept
    {
        geometrySurfaceNodeIndex_ = geometrySurfaceNodeIndex;
        ownerParticleIndex_ = ownerParticleIndex;
    }
} // namespace fundem
