/// @file neighborRangeCpu.cpp
#include "interaction/types/ContactHistoryRange.h"
#include "interaction/types/LevelSetParticleNeighbor.h"
#include "interaction/types/NeighborRange.h"

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
    void require(bool success, const char* description)
    {
        if (!success)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }
}

int main()
{
    using namespace fundem;
    NeighborRange range;
    ContactHistoryRange history;
    require(range.count() == 0 && range.beginOffset() == 0 && range.endOffset() == 0 && history.endOffset() == 0,
            "empty range defaults");

    const std::array<int, 3> counts{2, 0, 3};
    const std::array<int, 3> endOffsets{2, 2, 5};
    const std::array<int, 3> historyEndOffsets{0, 3, 4};
    std::array<ContactHistoryRange, 3> histories{};
    for (std::size_t ownerIndex = 0; ownerIndex < counts.size(); ++ownerIndex)
    {
        histories[ownerIndex].setEndOffset(historyEndOffsets[ownerIndex]);
        range.setCount(counts[ownerIndex]);
        range.setEndOffset(endOffsets[ownerIndex]);
        const int expectedBegin = ownerIndex == 0 ? 0 : endOffsets[ownerIndex - 1];
        require(range.count() == counts[ownerIndex] && range.beginOffset() == expectedBegin &&
                range.endOffset() == endOffsets[ownerIndex], "current half-open range");
    }

    constexpr int k_largestOffset = std::numeric_limits<int>::max();
    std::vector<NeighborRange> ranges(2);
    ranges[0].setCount(k_largestOffset - 1);
    ranges[1].setCount(1);
    require(NeighborRange::computeEndOffsets(ranges) == k_largestOffset &&
            ranges[0].endOffset() == k_largestOffset - 1 && ranges[1].endOffset() == k_largestOffset,
            "combined end offsets fit exactly");
    ranges[0].setCount(k_largestOffset);
    try
    {
        NeighborRange::computeEndOffsets(ranges);
        require(false, "unrepresentable search result");
    }
    catch (const std::length_error&)
    {
        require(ranges[0].endOffset() == k_largestOffset - 1 && ranges[1].endOffset() == k_largestOffset,
                "overflow leaves existing offsets intact");
    }

    range.setCount(0);
    range.setEndOffset(k_largestOffset);
    require(range.beginOffset() == k_largestOffset && range.endOffset() == k_largestOffset,
            "empty range at the largest representable end offset");
    require(histories[0].endOffset() == 0 && histories[1].endOffset() == 3 && histories[2].endOffset() == 4,
            "previous contact range ends");

    LevelSetParticleNeighbor neighbor;
    require(neighbor.neighborParticleIndex() == -1 && neighbor.totalContactArea() == 0, "empty candidate defaults");
    neighbor.setNeighborParticleIndex(7);
    neighbor.setTotalContactArea(0.25);
    neighbor.setTotalContactArea(neighbor.totalContactArea() + 0.5);
    require(neighbor.neighborParticleIndex() == 7 && neighbor.totalContactArea() == 0.75,
            "single pair accumulates both node areas");
}
