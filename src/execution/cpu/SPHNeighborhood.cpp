/// @file SPHNeighborhood.cpp
#include "execution/cpu/SPHNeighborhood.h"
#include "execution/sharedCore/sphFluidFunction.h"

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
        using Cell = std::array<std::int64_t, 3>;
        using Grid = std::map<Cell, std::vector<std::size_t>>;

        // Leave integer and floating-point headroom when converting search bounds to cells.
        constexpr Real k_maximumCellCoordinate = Real{std::int64_t{1} << 48};

        // rebuildFluid verifies that the cell width is finite and positive before querying the grid.
        Cell findCell(const Vec3& position, const Vec3& origin, Real width)
        {
            Cell cell{};
            for (std::size_t axis = 0; axis < cell.size(); ++axis)
            {
                const Real coordinate = std::floor((position[axis] - origin[axis]) / width);
                if (!(coordinate >= -k_maximumCellCoordinate && coordinate <= k_maximumCellCoordinate))
                {
                    throw std::length_error("SPH particle positions exceed the representable cell range.");
                }
                cell[axis] = static_cast<std::int64_t>(coordinate);
            }
            return cell;
        }

        bool isInsidePairSupport(const SPHParticle& first, const SPHParticle& second)
        {
            const Vec3 difference = first.position() - second.position();
            const Real support = 2 * computeSPHPairSmoothingLength(first.smoothingLength(), second.smoothingLength());
            return std::hypot(difference.x, difference.y, difference.z) < support;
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

        Vec3 minimum = particles.host(0).position();
        Vec3 maximum = minimum;
        Real maximumSmoothingLength = 0;
        for (std::size_t index = 0; index < particles.size(); ++index)
        {
            const auto& particle = particles.host(index);
            const Vec3& position = particle.position();
            minimum = componentMin(minimum, position);
            maximum = componentMax(maximum, position);
            maximumSmoothingLength = std::max(maximumSmoothingLength, particle.smoothingLength());
        }

        const Real width = 2 * maximumSmoothingLength;
        if (!(width > 0 && isFinite(width)))
        {
            throw std::invalid_argument("SPH grid cell width must be positive and finite.");
        }

        const Vec3 origin = 0.5 * minimum + 0.5 * maximum;
        Grid cells;
        for (std::size_t index = 0; index < particles.size(); ++index)
        {
            cells[findCell(particles.host(index).position(), origin, width)].push_back(index);
        }

        const Vec3 radius{width, width, width};
        std::vector<Pair> nextPairs;
        for (std::size_t index = 0; index < particles.size(); ++index)
        {
            const auto& particle = particles.host(index);
            const Vec3& position = particle.position();
            // Map the search box with the same coordinate conversion used for the stored cells.
            const Cell first = findCell(componentMax(position - radius, minimum), origin, width);
            const Cell last = findCell(componentMin(position + radius, maximum), origin, width);
            const auto firstPair = nextPairs.size();
            for (std::int64_t z = first[2]; z <= last[2]; ++z)
            {
                for (std::int64_t y = first[1]; y <= last[1]; ++y)
                {
                    for (std::int64_t x = first[0]; x <= last[0]; ++x)
                    {
                        const auto cell = cells.find({x, y, z});
                        if (cell == cells.end())
                        {
                            continue;
                        }
                        for (const std::size_t other : cell->second)
                        {
                            if (other > index && isInsidePairSupport(particle, particles.host(other)))
                            {
                                nextPairs.emplace_back(index, other);
                            }
                        }
                    }
                }
            }
            using Difference = std::vector<Pair>::difference_type;
            std::sort(nextPairs.begin() + static_cast<Difference>(firstPair), nextPairs.end());
        }

        std::vector<std::vector<std::size_t>> nextNeighbors(particles.size());
        for (const auto& [first, second] : nextPairs)
        {
            nextNeighbors[first].push_back(second);
            nextNeighbors[second].push_back(first);
        }
        pairs_.swap(nextPairs);
        neighbors_.swap(nextNeighbors);
    }
} // namespace fundem
