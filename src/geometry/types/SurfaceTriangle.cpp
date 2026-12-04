/// @file SurfaceTriangle.cpp
#include "SurfaceTriangle.h"

namespace fundem
{
    void SurfaceTriangle::setNodeIndices(const NodeIndices& nodeIndices) noexcept
    {
        for (int vertex = 0; vertex < 3; ++vertex)
        {
            nodeIndices_[vertex] = nodeIndices[vertex];
        }
    }

    bool SurfaceTriangle::isValid() const noexcept
    {
        return nodeIndices_[0] >= 0 && nodeIndices_[1] >= 0 && nodeIndices_[2] >= 0 &&
            nodeIndices_[0] != nodeIndices_[1] && nodeIndices_[1] != nodeIndices_[2] && nodeIndices_[2] != nodeIndices_[0];
    }
} // namespace fundem
