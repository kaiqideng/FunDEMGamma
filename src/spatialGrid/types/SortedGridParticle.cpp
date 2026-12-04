/// @file SortedGridParticle.cpp
#include "SortedGridParticle.h"

namespace fundem
{
    void SortedGridParticle::setCellHash(std::int64_t cellHash) noexcept
    {
        cellHash_ = cellHash;
    }

    void SortedGridParticle::setParticleIndex(int particleIndex) noexcept
    {
        particleIndex_ = particleIndex;
    }
} // namespace fundem
