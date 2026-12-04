/// @file updateParticleGridCellMappingKernel.h
#pragma once

#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"
#include "spatialGrid/storage/SpatialGridStorage.h"

#include <cuda/std/array>
#include <cuda_runtime_api.h>

namespace fundem
{
    /// Updates cell hashes, sorted particle rows and occupied cell ranges from uploaded sphere positions.
    /// Initialize the grid with build(), then upload it once. Call this function again when device positions change.
    /// Positions outside the domain map to its nearest boundary cell. Cell ranges use global sorted particle rows.
    /// The caller's stream orders subsequent access. Sparse updates synchronize it to publish occupied cell counts.
    /// @param[in,out] sphereGrid Initialized grid receiving the mapping for the current particle positions.
    /// @param stream Stream receiving the mapping work and any sparse occupied-count read.
    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& sphereGrid,
        const SphereStorage& spheres,
        cudaStream_t stream);

    /// Updates the particle-to-cell mapping from uploaded level-set positions within their initialized grid levels.
    /// @param[in,out] levelSetGrid Initialized grid receiving the mapping for the current particle positions.
    /// @param stream Stream receiving the mapping work and any sparse occupied-count read.
    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetGrid,
        const LevelSetParticleStorage& levelSetParticles,
        cudaStream_t stream);

    /// Maps device sphere positions after wrapping the enabled axes into the domain.
    /// Particle positions are unchanged. Other axes use the ordinary boundary-cell mapping.
    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& sphereGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream);

    /// Maps device level-set particle positions after wrapping the enabled axes into the domain.
    /// Particle positions are unchanged. Other axes use the ordinary boundary-cell mapping.
    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetGrid,
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream);
} // namespace fundem
