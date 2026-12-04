/// @file updateParticleGridCellMapping.h
#pragma once

#include "spatialGrid/storage/SpatialGridStorage.h"

#include <cuda/std/array>

namespace fundem
{
    /// Maps current host sphere positions to cells, sorts particle rows and updates each cell's range.
    /// Call after build() and again after motion. Upload the updated mapping before using it on a GPU.
    /// @param[in,out] sphereGrid Initialized grid and its particle and cell tables.
    void launchUpdateParticleGridCellMapping(SpatialGridStorage& sphereGrid, const SphereStorage& spheres);

    /// Updates the host mapping from current level-set particle positions using the initialized grid levels.
    /// @param[in,out] levelSetGrid Initialized grid and its particle and cell tables.
    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetGrid,
        const LevelSetParticleStorage& levelSetParticles);

    /// Maps host sphere positions after wrapping the enabled axes into the domain.
    /// Particle positions are unchanged. Other axes use the ordinary boundary-cell mapping.
    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& sphereGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes);

    /// Maps host level-set particle positions after wrapping the enabled axes into the domain.
    /// Particle positions are unchanged. Other axes use the ordinary boundary-cell mapping.
    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetGrid,
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes);
} // namespace fundem
