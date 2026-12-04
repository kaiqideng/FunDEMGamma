/// @file NeighborRange.cpp
#include "NeighborRange.h"

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace fundem
{
    void NeighborRange::setCount(int count) noexcept
    {
        count_ = count;
    }

    void NeighborRange::setEndOffset(int endOffset) noexcept
    {
        endOffset_ = endOffset;
    }

    int NeighborRange::computeEndOffsets(std::vector<NeighborRange>& ranges)
    {
        int totalEntryCount = 0;
        for (const NeighborRange& range : ranges)
        {
            if (range.count_ < 0)
            {
                throw std::invalid_argument("A neighbor count cannot be negative.");
            }
            if (range.count_ > std::numeric_limits<int>::max() - totalEntryCount)
            {
                throw std::length_error("The search result exceeds the range index capacity.");
            }
            totalEntryCount += range.count_;
        }
        int endOffset = 0;
        for (NeighborRange& range : ranges)
        {
            endOffset += range.count_;
            range.endOffset_ = endOffset;
        }
        return endOffset;
    }
} // namespace fundem
