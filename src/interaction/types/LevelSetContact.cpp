/// @file LevelSetContact.cpp
#include "LevelSetContact.h"

namespace fundem
{
    void LevelSetContact::setGlobalSurfaceNodeIndex(int globalSurfaceNodeIndex) noexcept
    {
        globalSurfaceNodeIndex_ = globalSurfaceNodeIndex;
    }

    void LevelSetContact::setArea(Real area) noexcept
    {
        area_ = area;
    }

    void LevelSetContact::setTangentialElasticEnergy(Real tangentialElasticEnergy) noexcept
    {
        tangentialElasticEnergy_ = tangentialElasticEnergy;
    }

    void LevelSetContact::setTangentialSpringDeformation(const Vec3& tangentialSpringDeformation) noexcept
    {
        tangentialSpringDeformation_ = tangentialSpringDeformation;
    }
} // namespace fundem
