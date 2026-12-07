/// @file SPHWallNeighborhood.h
#pragma once

#include "math/Vec3.h"
#include "particle/storage/SPHWallParticleStorage.h"
#include "particle/types/SPHParticle.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace fundem
{
    /// Owns an occupied-cell index for one snapshot of the wall positions.
    class SPHWallNeighborhood
    {
    public:
        /// Rebuilds the cell index from validated wall rows and a positive fluid support radius.
        /// @param wallParticles Wall rows at the positions to index.
        /// @param maximumSupportRadius Maximum fluid kernel support radius [m].
        void rebuild(const SPHWallParticleStorage& wallParticles, Real maximumSupportRadius);

        /// Visits the wall samples inside a fluid particle's kernel support.
        /// @tparam t_visit Callable receiving the wall row, sample, separation vector and distance.
        /// @param wallParticles Wall rows in the same order and pose used in the rebuild.
        /// @param fluidParticle Fluid row at the query position.
        /// @param visit Function called once for each neighboring wall sample.
        template <class t_visit>
        void visitNeighbors(const SPHWallParticleStorage& wallParticles,
                            const SPHParticle& fluidParticle,
                            t_visit&& visit) const
        {
            if (cells_.empty())
            {
                return;
            }
            const Real supportRadius = fluidParticle.supportRadius();
            const Vec3 supportExtent{supportRadius, supportRadius, supportRadius};
            const Vec3 minimumQuery = componentMax(minimumPosition_, fluidParticle.position() - supportExtent);
            const Vec3 maximumQuery = componentMin(maximumPosition_, fluidParticle.position() + supportExtent);
            if (minimumQuery.x > maximumQuery.x || minimumQuery.y > maximumQuery.y || minimumQuery.z > maximumQuery.z)
            {
                return;
            }
            const CellIndex firstCell = computeCellIndex(minimumQuery, gridOrigin_, cellWidth_);
            const CellIndex lastCell = computeCellIndex(maximumQuery, gridOrigin_, cellWidth_);
            for (std::int64_t cellZ = firstCell[2]; cellZ <= lastCell[2]; ++cellZ)
            {
                for (std::int64_t cellY = firstCell[1]; cellY <= lastCell[1]; ++cellY)
                {
                    for (std::int64_t cellX = firstCell[0]; cellX <= lastCell[0]; ++cellX)
                    {
                        const auto cell = cells_.find({cellX, cellY, cellZ});
                        if (cell == cells_.end())
                        {
                            continue;
                        }
                        for (std::size_t wallIndex : cell->second)
                        {
                            const auto& sample = wallParticles.host(wallIndex);
                            const Vec3 separation = fluidParticle.position() - sample.position();
                            const Real distance = std::hypot(separation.x, separation.y, separation.z);
                            if (distance < supportRadius)
                            {
                                visit(wallIndex, sample, separation, distance);
                            }
                        }
                    }
                }
            }
        }

    private:
        /// Index of one occupied grid cell, relative to the world origin used by the rebuild.
        using CellIndex = std::array<std::int64_t, 3>;

        /// Occupied wall grid cells and their ordered sample rows.
        using OccupiedCells = std::map<CellIndex, std::vector<std::size_t>>;

        /// Maps a position inside the wall bounds to its signed cell coordinates.
        /// @param position World position [m].
        /// @param gridOrigin World origin of the grid [m].
        /// @param cellWidth Positive cell width [m].
        /// @return Cell index in x, y and z order.
        static CellIndex computeCellIndex(const Vec3& position, const Vec3& gridOrigin, Real cellWidth) noexcept;

        OccupiedCells cells_;   ///< Wall sample rows by occupied cell.
        Vec3 minimumPosition_{}; ///< Minimum indexed wall coordinates [m].
        Vec3 maximumPosition_{}; ///< Maximum indexed wall coordinates [m].
        Vec3 gridOrigin_{};      ///< World origin of the grid [m].
        Real cellWidth_{};       ///< Cell width in each direction [m].
    };
} // namespace fundem
