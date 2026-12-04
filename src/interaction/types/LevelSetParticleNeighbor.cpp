/// @file LevelSetParticleNeighbor.cpp
#include "LevelSetParticleNeighbor.h"

namespace fundem
{
    void LevelSetParticleNeighbor::setNeighborParticleIndex(int neighborParticleIndex) noexcept
    {
        neighborParticleIndex_ = neighborParticleIndex;
    }

    void LevelSetParticleNeighbor::setTotalContactArea(Real totalContactArea) noexcept
    {
        totalContactArea_ = totalContactArea;
    }

    void LevelSetParticleNeighbor::setTotalPenetratingNodeArea(Real totalPenetratingNodeArea) noexcept
    {
        totalPenetratingNodeArea_ = totalPenetratingNodeArea;
    }
} // namespace fundem
