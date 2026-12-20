/// @file NeighborRange.cpp
#include "NeighborRange.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace fundem
{
#ifdef _OPENMP
    namespace
    {
        /// Scans disjoint, nonempty blocks. Returns -1 before writing any offsets if a count is invalid.
        /// The caller then runs the serial validator to report the first error in original row order.
        int launchComputeBlockEndOffsets(std::vector<NeighborRange>& ranges, int blockCount)
        {
            std::vector<int> blockOffsets(blockCount);
            // This path requires at least two blocks. The final block takes any remaining rows.
            const std::size_t blockSize = ranges.size() / blockCount;
#pragma omp parallel for schedule(static) num_threads(blockCount)
            for (int block = 0; block < blockCount; ++block)
            {
                const auto begin = block * blockSize;
                const auto end = block + 1 == blockCount ? ranges.size() : begin + blockSize;
                int total = 0;
                for (auto row = begin; row < end; ++row)
                {
                    const int count = ranges[row].count();
                    if (count < 0 || count > std::numeric_limits<int>::max() - total)
                    {
                        total = -1;
                        break;
                    }
                    total += count;
                }
                blockOffsets[block] = total;
            }
            int totalCount = 0;
            for (int& blockOffset : blockOffsets)
            {
                const int blockTotal = blockOffset;
                if (blockTotal < 0 || blockTotal > std::numeric_limits<int>::max() - totalCount)
                {
                    return -1;
                }
                blockOffset = totalCount;
                totalCount += blockTotal;
            }
#pragma omp parallel for schedule(static) num_threads(blockCount)
            for (int block = 0; block < blockCount; ++block)
            {
                const auto begin = block * blockSize;
                const auto end = block + 1 == blockCount ? ranges.size() : begin + blockSize;
                int endOffset = blockOffsets[block];
                for (auto row = begin; row < end; ++row)
                {
                    endOffset += ranges[row].count();
                    ranges[row].setEndOffset(endOffset);
                }
            }
            return totalCount;
        }
    } // namespace
#endif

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
#ifdef _OPENMP
        constexpr std::size_t k_minimumRowsPerBlock = 16384;
        const auto blockCount = std::min<std::size_t>(omp_get_max_threads(), ranges.size() / k_minimumRowsPerBlock);
        if (blockCount > 1)
        {
            const int totalCount = launchComputeBlockEndOffsets(ranges, static_cast<int>(blockCount));
            if (totalCount >= 0)
            {
                return totalCount;
            }
        }
#endif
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
