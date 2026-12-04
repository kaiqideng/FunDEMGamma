/// @file Indexing.h
#pragma once

#include "Constants.h"
#include "Vec3.h"

#include <climits>
#include <cstdint>
#include <limits>

namespace fundem
{
    namespace detail
    {
        inline constexpr Real k_gridSearchRoundoff = 16 * std::numeric_limits<Real>::epsilon();
    } // namespace detail

    /// Maps a continuous cell coordinate to a grid axis with at least one cell.
    FUNDEM_MATH_HD constexpr int clampSpatialGridCoordinate(Real gridPosition, int cellCount) noexcept
    {
        if (gridPosition <= 0)
        {
            return 0;
        }
        if (gridPosition >= cellCount - 1)
        {
            return cellCount - 1;
        }
        return static_cast<int>(gridPosition);
    }

    /// Returns inclusive cell indices for an axis-aligned search interval in a configured grid.
    /// @param[out] firstCell First candidate cell, clamped to the grid.
    /// @param[out] lastCell Last candidate cell, clamped to the grid.
    /// @param offsetFromMinimum Position relative to the lower grid boundary [m].
    /// @param reach Search radius [m].
    /// @param inverseCellSize Reciprocal cell width [1/m].
    /// @param cellCount Positive number of cells along this axis.
    FUNDEM_MATH_HD inline void computeSpatialGridSearchCellRange(
        int& firstCell,
        int& lastCell,
        Real offsetFromMinimum,
        Real reach,
        Real inverseCellSize,
        int cellCount) noexcept
    {
        // The bound and a tangent particle's hash use separately rounded offsets, radii and cell coordinates.
        // Scale by the operands before subtraction so cancellation near the lower grid face is covered.
        const Real roundoff = detail::k_gridSearchRoundoff * (detail::abs(offsetFromMinimum) + reach);
        firstCell = clampSpatialGridCoordinate(((offsetFromMinimum - reach) - roundoff) * inverseCellSize, cellCount);
        lastCell = clampSpatialGridCoordinate(((offsetFromMinimum + reach) + roundoff) * inverseCellSize, cellCount);
    }

    /// Flattens a zero-based grid coordinate with consecutive entries along x, then y, then z.
    /// @param countsPerAxis Positive grid dimensions in x, y, z order.
    /// @return Linear index, or -1 for an out-of-bounds coordinate or an index larger than INT_MAX.
    FUNDEM_MATH_HD constexpr int linearGridIndex(const int (&countsPerAxis)[3], int x, int y, int z) noexcept
    {
        if (x < 0 || x >= countsPerAxis[0] || y < 0 || y >= countsPerAxis[1] || z < 0 || z >= countsPerAxis[2])
        {
            return -1;
        }
        const std::int64_t rowIndex = static_cast<std::int64_t>(z) * countsPerAxis[1] + y;
        if (rowIndex > INT_MAX)
        {
            return -1;
        }
        const std::int64_t index = rowIndex * countsPerAxis[0] + x;
        return index <= INT_MAX ? static_cast<int>(index) : -1;
    }

    /// Flattens an in-bounds coordinate in a configured spatial grid, with x contiguous.
    /// Grid configuration guarantees that all three dimensions are positive and their product fits in int64_t.
    FUNDEM_MATH_HD constexpr std::int64_t spatialGridCellHash(
        const int (&countsPerAxis)[3],
        int x,
        int y,
        int z) noexcept
    {
        return (static_cast<std::int64_t>(z) * countsPerAxis[1] + y) * countsPerAxis[0] + x;
    }

    /// Maps a particle center to the nearest in-domain cell on a configured grid level.
    FUNDEM_MATH_HD constexpr std::int64_t computeParticleCellHash(
        const Vec3& particlePosition,
        const Vec3& minimumBoundary,
        const Vec3& inverseCellSize,
        const int (&cellCountsPerAxis)[3]) noexcept
    {
        const Vec3 cellCoordinates = hadamardProduct(particlePosition - minimumBoundary, inverseCellSize);
        const int cellX = clampSpatialGridCoordinate(cellCoordinates.x, cellCountsPerAxis[0]);
        const int cellY = clampSpatialGridCoordinate(cellCoordinates.y, cellCountsPerAxis[1]);
        const int cellZ = clampSpatialGridCoordinate(cellCoordinates.z, cellCountsPerAxis[2]);
        return spatialGridCellHash(cellCountsPerAxis, cellX, cellY, cellZ);
    }

    /// Finds the inclusive candidate cell bounds on one grid level.
    /// @return Number of x-directed rows in the search box.
    FUNDEM_MATH_HD inline std::int64_t computeGridSearchBounds(
        int (&minimumCellCoordinates)[3],
        int (&maximumCellCoordinates)[3],
        const Vec3& queryPosition,
        const Vec3& minimumBoundary,
        const Vec3& inverseCellSize,
        const int (&cellCountsPerAxis)[3],
        Real searchRadius) noexcept
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            const Real offsetFromMinimum = queryPosition[axis] - minimumBoundary[axis];
            computeSpatialGridSearchCellRange(
                minimumCellCoordinates[axis], maximumCellCoordinates[axis],
                offsetFromMinimum, searchRadius, inverseCellSize[axis], cellCountsPerAxis[axis]);
        }
        return static_cast<std::int64_t>(maximumCellCoordinates[1] - minimumCellCoordinates[1] + 1) *
               (maximumCellCoordinates[2] - minimumCellCoordinates[2] + 1);
    }

    /// Returns whether an occupied cell is inside the inclusive search bounds.
    FUNDEM_MATH_HD constexpr bool isGridCellInSearchBounds(
        const int (&minimumCellCoordinates)[3],
        const int (&maximumCellCoordinates)[3],
        const int (&cellCountsPerAxis)[3],
        std::int64_t cellHash) noexcept
    {
        // SpatialGridStorage configures at least one cell along each axis.
        const auto cellHashWithoutX = cellHash / cellCountsPerAxis[0];
        const auto cellX = cellHash % cellCountsPerAxis[0];
        const auto cellY = cellHashWithoutX % cellCountsPerAxis[1];
        const auto cellZ = cellHashWithoutX / cellCountsPerAxis[1];
        return cellX >= minimumCellCoordinates[0] && cellX <= maximumCellCoordinates[0] &&
               cellY >= minimumCellCoordinates[1] && cellY <= maximumCellCoordinates[1] &&
               cellZ >= minimumCellCoordinates[2] && cellZ <= maximumCellCoordinates[2];
    }

    /// Assigns a dense zero-based index to an unordered pair, including pairs of equal indices.
    /// @return A stable 64-bit pair index, or -1 if either input is negative.
    FUNDEM_MATH_HD constexpr std::int64_t unorderedPairIndex(int firstIndex, int secondIndex) noexcept
    {
        if (firstIndex < 0 || secondIndex < 0)
        {
            return -1;
        }
        const std::int64_t largerIndex = firstIndex > secondIndex ? firstIndex : secondIndex;
        const int smallerIndex = firstIndex < secondIndex ? firstIndex : secondIndex;
        return largerIndex * (largerIndex + 1) / 2 + smallerIndex;
    }

    /// Recovers the ordered indices stored at a dense unordered pair index.
    /// @return False if the row exceeds the largest pair of int indices. Both outputs retain their values on failure.
    FUNDEM_MATH_HD constexpr bool tryUnorderedPairIndices(
        int& firstIndex,
        int& secondIndex,
        std::uint64_t pairIndex) noexcept
    {
        if (pairIndex > static_cast<std::uint64_t>(unorderedPairIndex(INT_MAX, INT_MAX)))
        {
            return false;
        }
        int lowerBound = 0;
        int upperBound = pairIndex < INT_MAX ? static_cast<int>(pairIndex) : INT_MAX;
        // The diagonal (i,i) ends the block of pairs whose larger index is i.
        while (lowerBound < upperBound)
        {
            const int middle = lowerBound + (upperBound - lowerBound) / 2;
            if (static_cast<std::uint64_t>(unorderedPairIndex(middle, middle)) < pairIndex)
            {
                lowerBound = middle + 1;
            }
            else
            {
                upperBound = middle;
            }
        }
        firstIndex = static_cast<int>(pairIndex - unorderedPairIndex(0, lowerBound));
        secondIndex = lowerBound;
        return true;
    }
} // namespace fundem
