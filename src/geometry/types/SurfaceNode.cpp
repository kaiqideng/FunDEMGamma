/// @file SurfaceNode.cpp
#include "SurfaceNode.h"

#include "math/Constants.h"
#include "math/Vec3.h"

namespace fundem
{
    void SurfaceNode::setLocalPosition(const Vec3& localPosition) noexcept
    {
        localPosition_ = localPosition;
    }

    void SurfaceNode::setArea(Real area) noexcept
    {
        area_ = area;
    }

    bool SurfaceNode::isValid() const noexcept
    {
        return isFinite(localPosition_) && isFinite(area_) && area_ > 0;
    }
} // namespace fundem
