/// @file GridCell.cpp
#include "GridCell.h"

namespace fundem
{
    void GridCell::setCellHash(std::int64_t cellHash) noexcept
    {
        cellHash_ = cellHash;
    }

    void GridCell::setSortedParticleRowBegin(int sortedParticleRowBegin) noexcept
    {
        sortedParticleRowBegin_ = sortedParticleRowBegin;
    }

    void GridCell::setSortedParticleRowEnd(int sortedParticleRowEnd) noexcept
    {
        sortedParticleRowEnd_ = sortedParticleRowEnd;
    }
} // namespace fundem
