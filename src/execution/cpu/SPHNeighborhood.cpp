/// @file SPHNeighborhood.cpp
#include "SPHNeighborhood.h"

#include "execution/sharedCore/sphFluidFunction.h"
#include "math/Vec3.h"
#include "particle/types/SPHParticle.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>

namespace fundem
{
    namespace
    {
        /// Signed cell coordinates relative to the grid origin.
        using GridCellIndex = std::array<std::int64_t, 3>;
        /// Stores particle rows for occupied cells only.
        using OccupiedCells = std::map<GridCellIndex, std::vector<std::size_t>>;

        // Leave integer and floating-point headroom when converting search bounds to cells.
        constexpr Real k_maximumCellCoordinate = Real{std::int64_t{1} << 48};

        /// Maps a world position to the three integer coordinates of its cell.
        /// @param position World position to map [m].
        /// @param gridOrigin World position of the grid origin [m].
        /// @param cellWidth Positive finite width along every grid axis [m].
        /// @throws std::length_error if an axis index exceeds the supported range.
        GridCellIndex computeCellIndex(const Vec3& position, const Vec3& gridOrigin, Real cellWidth)
        {
            GridCellIndex cellIndex{};
            for (std::size_t axis = 0; axis < cellIndex.size(); ++axis)
            {
                // rebuildFluid verifies the cell width is positive and finite before mapping positions.
                const Real cellCoordinate = std::floor((position[axis] - gridOrigin[axis]) / cellWidth);
                if (!(cellCoordinate >= -k_maximumCellCoordinate && cellCoordinate <= k_maximumCellCoordinate))
                {
                    throw std::length_error("SPH particle positions exceed the representable cell range.");
                }
                cellIndex[axis] = static_cast<std::int64_t>(cellCoordinate);
            }
            return cellIndex;
        }

        /// Tests whether two distinct particle rows are strictly inside their shared support.
        /// @param firstParticle Particle from the current query row.
        /// @param secondParticle Particle from a candidate row.
        bool isInsidePairSupport(const SPHParticle& firstParticle, const SPHParticle& secondParticle)
        {
            const Vec3 separation = firstParticle.position() - secondParticle.position();
            const Real pairSupportRadius =
                2 * computeSPHPairSmoothingLength(firstParticle.smoothingLength(), secondParticle.smoothingLength());
            return std::hypot(separation.x, separation.y, separation.z) < pairSupportRadius;
        }
    } // namespace

    void SPHNeighborhood::rebuildFluid(const SPHParticleStorage& particles)
    {
        if (particles.size() == 0)
        {
            pairs_.clear();
            neighbors_.clear();
            return;
        }

        Vec3 minimumPosition = particles.host(0).position();
        Vec3 maximumPosition = minimumPosition;
        Real maximumSmoothingLength = 0;
        for (std::size_t particleIndex = 0; particleIndex < particles.size(); ++particleIndex)
        {
            const auto& particle = particles.host(particleIndex);
            const Vec3& position = particle.position();
            minimumPosition = componentMin(minimumPosition, position);
            maximumPosition = componentMax(maximumPosition, position);
            maximumSmoothingLength = std::max(maximumSmoothingLength, particle.smoothingLength());
        }

        const Real cellWidth = 2 * maximumSmoothingLength;
        if (!(cellWidth > 0 && isFinite(cellWidth)))
        {
            throw std::invalid_argument("SPH grid cell width must be positive and finite.");
        }

        const Vec3 gridOrigin = 0.5 * minimumPosition + 0.5 * maximumPosition;
        OccupiedCells occupiedCells;
        for (std::size_t particleIndex = 0; particleIndex < particles.size(); ++particleIndex)
        {
            const GridCellIndex cellIndex =
                computeCellIndex(particles.host(particleIndex).position(), gridOrigin, cellWidth);
            occupiedCells[cellIndex].push_back(particleIndex);
        }

        const Vec3 searchHalfExtent{cellWidth, cellWidth, cellWidth};
        std::vector<Pair> nextPairs;
        for (std::size_t particleIndex = 0; particleIndex < particles.size(); ++particleIndex)
        {
            const auto& particle = particles.host(particleIndex);
            const Vec3& position = particle.position();
            // Map the search box with the same coordinate conversion used for the stored cells.
            const GridCellIndex firstCellIndex =
                computeCellIndex(componentMax(position - searchHalfExtent, minimumPosition), gridOrigin, cellWidth);
            const GridCellIndex lastCellIndex =
                computeCellIndex(componentMin(position + searchHalfExtent, maximumPosition), gridOrigin, cellWidth);
            const auto firstPairOffset = nextPairs.size();
            for (std::int64_t cellZ = firstCellIndex[2]; cellZ <= lastCellIndex[2]; ++cellZ)
            {
                for (std::int64_t cellY = firstCellIndex[1]; cellY <= lastCellIndex[1]; ++cellY)
                {
                    for (std::int64_t cellX = firstCellIndex[0]; cellX <= lastCellIndex[0]; ++cellX)
                    {
                        const auto cell = occupiedCells.find({cellX, cellY, cellZ});
                        if (cell == occupiedCells.end())
                        {
                            continue;
                        }
                        for (const std::size_t candidateIndex : cell->second)
                        {
                            if (candidateIndex > particleIndex &&
                                isInsidePairSupport(particle, particles.host(candidateIndex)))
                            {
                                nextPairs.emplace_back(particleIndex, candidateIndex);
                            }
                        }
                    }
                }
            }
            using PairOffset = std::vector<Pair>::difference_type;
            std::sort(nextPairs.begin() + static_cast<PairOffset>(firstPairOffset), nextPairs.end());
        }

        std::vector<std::vector<std::size_t>> nextNeighbors(particles.size());
        for (const auto& [firstParticleIndex, secondParticleIndex] : nextPairs)
        {
            nextNeighbors[firstParticleIndex].push_back(secondParticleIndex);
            nextNeighbors[secondParticleIndex].push_back(firstParticleIndex);
        }
        pairs_.swap(nextPairs);
        neighbors_.swap(nextNeighbors);
    }

    const std::vector<SPHNeighborhood::Pair>& SPHNeighborhood::pairs() const noexcept
    {
        return pairs_;
    }

    const std::vector<std::size_t>& SPHNeighborhood::neighbors(std::size_t particleIndex) const
    {
        return neighbors_.at(particleIndex);
    }
} // namespace fundem
