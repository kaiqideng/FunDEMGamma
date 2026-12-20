/// @file SortedGridParticle.cpp
#include "SortedGridParticle.h"

namespace fundem
{
    void SortedGridParticle::setCellHash(std::int64_t spatialCellHash) noexcept
    {
        cellHash_ = spatialCellHash;
    }

    void SortedGridParticle::setParticleIndex(int particleIndex) noexcept
    {
        particleIndex_ = particleIndex;
    }
} // namespace fundem
