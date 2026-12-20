/// @file updateParticleGridCellMappingKernel.h
#pragma once

#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"
#include "spatialGrid/storage/SpatialGridStorage.h"

#include <cuda/std/array>
#include <cuda_runtime_api.h>

namespace fundem
{
    /// Updates spatial cell hashes and particle ranges from uploaded sphere positions.
    /// Build and upload the spatial grid once. Update the mapping when device positions change.
    /// Positions outside the domain map to its nearest boundary cell. Cell ranges use global sorted particle rows.
    /// The caller's stream orders subsequent access. Sparse updates synchronize it to publish occupied cell counts.
    /// @param[in,out] sphereSpatialGrid Spatial grid for the current particle positions.
    /// @param stream Stream receiving the mapping work and any sparse occupied-count read.
    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& sphereSpatialGrid,
        const SphereStorage& spheres,
        cudaStream_t stream);

    /// Updates spatial cell assignments of uploaded level-set particles in each spatial grid level.
    /// @param[in,out] levelSetParticleSpatialGrid Spatial grid for the current particle positions.
    /// @param stream Stream receiving the mapping work and any sparse occupied-count read.
    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetParticleSpatialGrid,
        const LevelSetParticleStorage& levelSetParticles,
        cudaStream_t stream);

    /// Maps device sphere positions after wrapping the enabled axes into the domain.
    /// Particle positions are unchanged. Other axes use the ordinary boundary-cell mapping.
    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& sphereSpatialGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream);

    /// Maps device level-set particle positions after wrapping the enabled axes into the domain.
    /// Particle positions are unchanged. Other axes use the ordinary boundary-cell mapping.
    void launchUpdateParticleGridCellMapping(
        SpatialGridStorage& levelSetParticleSpatialGrid,
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream);
} // namespace fundem
