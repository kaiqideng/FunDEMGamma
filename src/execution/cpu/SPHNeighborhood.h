/// @file SPHNeighborhood.h
#pragma once

#include "particle/storage/SPHParticleStorage.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace fundem
{
    /// Owns the CPU fluid pair list and reciprocal neighbor rows for the last completed rebuild.
    class SPHNeighborhood
    {
    public:
        /// Two particle row indices in ascending order.
        using Pair = std::pair<std::size_t, std::size_t>;

        /// Replaces the pair and neighbor lists using cells of width 2h_max and pair support 2 max(h_i, h_j).
        /// References to pair entries and neighbor rows expire after a successful rebuild.
        /// @param particles Host rows with solver-validated finite positions [m] and positive smoothing lengths [m].
        /// @throws std::invalid_argument if the chosen cell width is nonpositive or nonfinite.
        /// @throws std::length_error if the cell coordinates exceed the supported range.
        void rebuildFluid(const SPHParticleStorage& particles);

        /// Returns all pairs once in lexicographic order, with the smaller row index first.
        const std::vector<Pair>& pairs() const noexcept;

        /// Returns the particle's reciprocal neighbors in ascending row index order.
        /// @param particleIndex Particle row in the last completed rebuild.
        /// @throws std::out_of_range if the particle row is absent.
        const std::vector<std::size_t>& neighbors(std::size_t particleIndex) const;

    private:
        std::vector<Pair> pairs_; ///< Canonical fluid pairs in row order.
        std::vector<std::vector<std::size_t>> neighbors_; ///< Reciprocal neighbor indices by particle row.
    };
} // namespace fundem
