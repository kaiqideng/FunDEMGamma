/// @file SPHWallNeighborhood.cpp
#include "SPHWallNeighborhood.h"

#include <stdexcept>

namespace fundem
{
    namespace
    {
        /// Largest absolute scaled coordinate accepted for wall cell indexing.
        constexpr Real k_maximumWallCellCoordinate = Real{std::int64_t{1} << 48};
    } // namespace

    void SPHWallNeighborhood::rebuild(const SPHWallParticleStorage& wallParticles, Real maximumSupportRadius)
    {
        if (wallParticles.size() == 0)
        {
            cells_.clear();
            return;
        }
        if (!(maximumSupportRadius > 0 && isFinite(maximumSupportRadius)))
        {
            throw std::invalid_argument("SPH wall grid cell width must be positive and finite.");
        }

        Vec3 minimumPosition = wallParticles.host(0).position();
        if (!isFinite(minimumPosition))
        {
            throw std::invalid_argument("SPH wall grid requires finite world positions.");
        }
        Vec3 maximumPosition = minimumPosition;
        for (std::size_t wallIndex = 1; wallIndex < wallParticles.size(); ++wallIndex)
        {
            const auto& position = wallParticles.host(wallIndex).position();
            if (!isFinite(position))
            {
                throw std::invalid_argument("SPH wall grid requires finite world positions.");
            }
            minimumPosition = componentMin(minimumPosition, position);
            maximumPosition = componentMax(maximumPosition, position);
        }
        const Vec3 gridOrigin = 0.5 * minimumPosition + 0.5 * maximumPosition;
        // The cell width check above guarantees a positive divisor.
        const Vec3 scaledExtent = (maximumPosition - minimumPosition) / maximumSupportRadius;
        if (!(scaledExtent.x <= k_maximumWallCellCoordinate && scaledExtent.y <= k_maximumWallCellCoordinate &&
              scaledExtent.z <= k_maximumWallCellCoordinate))
        {
            throw std::length_error("SPH wall particle positions exceed the supported cell range.");
        }

        OccupiedCells occupiedCells;
        for (std::size_t wallIndex = 0; wallIndex < wallParticles.size(); ++wallIndex)
        {
            const CellIndex cellIndex =
                computeCellIndex(wallParticles.host(wallIndex).position(), gridOrigin, maximumSupportRadius);
            occupiedCells[cellIndex].push_back(wallIndex);
        }
        cells_.swap(occupiedCells);
        minimumPosition_ = minimumPosition;
        maximumPosition_ = maximumPosition;
        gridOrigin_ = gridOrigin;
        cellWidth_ = maximumSupportRadius;
    }

    SPHWallNeighborhood::CellIndex
    SPHWallNeighborhood::computeCellIndex(const Vec3& position, const Vec3& gridOrigin, Real cellWidth) noexcept
    {
        CellIndex cellIndex{};
        for (std::size_t axis = 0; axis < cellIndex.size(); ++axis)
        {
            // rebuild validates the cell width and the range of every position within the wall bounds.
            const Real coordinate = std::floor((position[axis] - gridOrigin[axis]) / cellWidth);
            cellIndex[axis] = static_cast<std::int64_t>(coordinate);
        }
        return cellIndex;
    }
} // namespace fundem
