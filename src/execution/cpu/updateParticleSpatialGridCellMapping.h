/// @file updateParticleSpatialGridCellMapping.h
#pragma once

#include "spatialGrid/storage/SpatialGridStorage.h"
#include "math/FixedArray.h"

namespace fundem
{
    /// Maps current host sphere positions to spatial cells, sorts particles and updates each cell's range.
    /// Call after build() and again after motion. Upload the updated mapping before using it on a GPU.
    /// @param[in,out] sphereSpatialGrid Initialized spatial grid and its particle and cell tables.
    void launchUpdateParticleSpatialGridCellMapping(
        SpatialGridStorage& sphereSpatialGrid,
        const SphereStorage& spheres);

    /// Updates the host mapping from current level-set particle positions using the spatial grid levels.
    /// @param[in,out] levelSetParticleSpatialGrid Initialized spatial grid and its particle and cell tables.
    void launchUpdateParticleSpatialGridCellMapping(
        SpatialGridStorage& levelSetParticleSpatialGrid,
        const LevelSetParticleStorage& levelSetParticles);

    /// Maps host sphere positions after wrapping the enabled axes into the domain.
    /// Particle positions are unchanged. Other axes use the ordinary boundary-cell mapping.
    void launchUpdateParticleSpatialGridCellMapping(
        SpatialGridStorage& sphereSpatialGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes);

    /// Maps host level-set particle positions after wrapping the enabled axes into the domain.
    /// Particle positions are unchanged. Other axes use the ordinary boundary-cell mapping.
    void launchUpdateParticleSpatialGridCellMapping(
        SpatialGridStorage& levelSetParticleSpatialGrid,
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes);

    /// Updates only host rows and occupied ranges for level-set particle contacts.
    /// Hybrid keeps an independent GPU mapping for sphere-to-level-set graph replay and recapture.
    void launchUpdateLevelSetParticleSpatialGridCellMappingHost(
        SpatialGridStorage& levelSetParticleSpatialGrid,
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes);
} // namespace fundem
