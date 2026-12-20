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
        inline constexpr Real k_spatialGridSearchRoundoff = 16 * std::numeric_limits<Real>::epsilon();
    } // namespace detail

    /// Maps a continuous cell coordinate to a spatial grid axis with at least one cell.
    FUNDEM_MATH_HD constexpr int clampSpatialGridCoordinate(Real spatialCellCoordinate, int spatialCellCount) noexcept
    {
        if (spatialCellCoordinate <= 0)
        {
            return 0;
        }
        if (spatialCellCoordinate >= spatialCellCount - 1)
        {
            return spatialCellCount - 1;
        }
        return static_cast<int>(spatialCellCoordinate);
    }

    /// Returns inclusive cell indices for an axis-aligned search interval in a configured spatial grid.
    /// @param[out] firstSpatialCellIndex First candidate cell, clamped to the grid.
    /// @param[out] lastSpatialCellIndex Last candidate cell, clamped to the grid.
    /// @param offsetFromSpatialGridMinimum Position relative to the lower grid boundary [m].
    /// @param searchRadius Search radius [m].
    /// @param inverseSpatialCellSize Reciprocal cell width [1/m].
    /// @param spatialCellCount Positive number of cells along this axis.
    FUNDEM_MATH_HD inline void computeSpatialGridSearchCellRange(
        int& firstSpatialCellIndex,
        int& lastSpatialCellIndex,
        Real offsetFromSpatialGridMinimum,
        Real searchRadius,
        Real inverseSpatialCellSize,
        int spatialCellCount) noexcept
    {
        // The bound and a tangent particle's hash use separately rounded offsets, radii and cell coordinates.
        // Scale by the operands before subtraction so cancellation near the lower grid face is covered.
        const Real searchRadiusRoundoff =
            detail::k_spatialGridSearchRoundoff * (detail::abs(offsetFromSpatialGridMinimum) + searchRadius);
        firstSpatialCellIndex = clampSpatialGridCoordinate(
            ((offsetFromSpatialGridMinimum - searchRadius) - searchRadiusRoundoff) * inverseSpatialCellSize,
            spatialCellCount);
        lastSpatialCellIndex = clampSpatialGridCoordinate(
            ((offsetFromSpatialGridMinimum + searchRadius) + searchRadiusRoundoff) * inverseSpatialCellSize,
            spatialCellCount);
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
        const std::int64_t linearIndex = rowIndex * countsPerAxis[0] + x;
        return linearIndex <= INT_MAX ? static_cast<int>(linearIndex) : -1;
    }

    /// Flattens an in-bounds coordinate in a configured spatial grid, with x contiguous.
    /// Grid configuration guarantees that all three dimensions are positive and their product fits in int64_t.
    FUNDEM_MATH_HD constexpr std::int64_t spatialGridCellHash(
        const int (&spatialCellCountsPerAxis)[3],
        int x,
        int y,
        int z) noexcept
    {
        return (static_cast<std::int64_t>(z) * spatialCellCountsPerAxis[1] + y) * spatialCellCountsPerAxis[0] + x;
    }

    /// Maps a particle center to the nearest in-domain cell on a configured grid level.
    FUNDEM_MATH_HD constexpr std::int64_t computeParticleSpatialCellHash(
        const Vec3& particlePosition,
        const Vec3& minimumBoundary,
        const Vec3& inverseSpatialCellSize,
        const int (&spatialCellCountsPerAxis)[3]) noexcept
    {
        const Vec3 spatialCellCoordinates = hadamardProduct(particlePosition - minimumBoundary, inverseSpatialCellSize);
        const int spatialCellX = clampSpatialGridCoordinate(spatialCellCoordinates.x, spatialCellCountsPerAxis[0]);
        const int spatialCellY = clampSpatialGridCoordinate(spatialCellCoordinates.y, spatialCellCountsPerAxis[1]);
        const int spatialCellZ = clampSpatialGridCoordinate(spatialCellCoordinates.z, spatialCellCountsPerAxis[2]);
        return spatialGridCellHash(spatialCellCountsPerAxis, spatialCellX, spatialCellY, spatialCellZ);
    }

    /// Finds the inclusive candidate cell bounds on one spatial grid level.
    /// @return Number of x-directed rows in the search box.
    FUNDEM_MATH_HD inline std::int64_t computeSpatialGridSearchBounds(
        int (&minimumSpatialCellCoordinates)[3],
        int (&maximumSpatialCellCoordinates)[3],
        const Vec3& spatialQueryPosition,
        const Vec3& minimumBoundary,
        const Vec3& inverseSpatialCellSize,
        const int (&spatialCellCountsPerAxis)[3],
        Real searchRadius) noexcept
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            const Real offsetFromSpatialGridMinimum = spatialQueryPosition[axis] - minimumBoundary[axis];
            computeSpatialGridSearchCellRange(minimumSpatialCellCoordinates[axis],
                                              maximumSpatialCellCoordinates[axis],
                                              offsetFromSpatialGridMinimum,
                                              searchRadius,
                                              inverseSpatialCellSize[axis],
                                              spatialCellCountsPerAxis[axis]);
        }
        return static_cast<std::int64_t>(maximumSpatialCellCoordinates[1] - minimumSpatialCellCoordinates[1] + 1) *
               (maximumSpatialCellCoordinates[2] - minimumSpatialCellCoordinates[2] + 1);
    }

    /// Returns whether an occupied spatial cell is inside the inclusive search bounds.
    FUNDEM_MATH_HD constexpr bool isSpatialCellInSearchBounds(
        const int (&minimumSpatialCellCoordinates)[3],
        const int (&maximumSpatialCellCoordinates)[3],
        const int (&spatialCellCountsPerAxis)[3],
        std::int64_t spatialCellHash) noexcept
    {
        // SpatialGridStorage configures at least one cell along each axis.
        const auto spatialCellHashWithoutX = spatialCellHash / spatialCellCountsPerAxis[0];
        const auto spatialCellX = spatialCellHash % spatialCellCountsPerAxis[0];
        const auto spatialCellY = spatialCellHashWithoutX % spatialCellCountsPerAxis[1];
        const auto spatialCellZ = spatialCellHashWithoutX / spatialCellCountsPerAxis[1];
        return spatialCellX >= minimumSpatialCellCoordinates[0] && spatialCellX <= maximumSpatialCellCoordinates[0] &&
               spatialCellY >= minimumSpatialCellCoordinates[1] && spatialCellY <= maximumSpatialCellCoordinates[1] &&
               spatialCellZ >= minimumSpatialCellCoordinates[2] && spatialCellZ <= maximumSpatialCellCoordinates[2];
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
