/// @file SPHNeighborhood.h
#pragma once

#include "particle/storage/SPHParticleStorage.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace fundem
{
    /// Sparse CPU neighborhood for the fluid's current host positions and smoothing lengths.
    class SPHNeighborhood
    {
    public:
        using Pair = std::pair<std::size_t, std::size_t>;

        /// Rebuilds with one grid cell width of 2h_max and pair support of 2 max(h_i, h_j).
        /// The solver supplies finite positions and positive smoothing lengths.
        void rebuildFluid(const SPHParticleStorage& particles);

        /// Returns all pairs once in lexicographic order, with the smaller row index first.
        const std::vector<Pair>& pairs() const noexcept { return pairs_; }

        /// Returns the reciprocal neighbor row in ascending particle index order.
        const std::vector<std::size_t>& neighbors(std::size_t index) const { return neighbors_.at(index); }

    private:
        std::vector<Pair> pairs_;
        std::vector<std::vector<std::size_t>> neighbors_;
    };
} // namespace fundem
