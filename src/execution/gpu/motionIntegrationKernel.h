/// @file motionIntegrationKernel.h
#pragma once

#include "math/Constants.h"
#include "math/Vec3.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

#include <cuda_runtime_api.h>

namespace fundem
{
    /// Advances sphere velocities from the assembled device loads and gravity.
    void launchIntegrateParticleVelocities(
        SphereStorage& particles,
        const Vec3& gravity,
        Real timeStep,
        cudaStream_t stream);

    /// Advances level-set particle velocities from the assembled device loads and gravity.
    void launchIntegrateParticleVelocities(
        LevelSetParticleStorage& particles,
        const Vec3& gravity,
        Real timeStep,
        cudaStream_t stream);

    /// Advances sphere positions and orientations using their current device velocities.
    void launchIntegrateParticlePoses(SphereStorage& particles, Real timeStep, cudaStream_t stream);

    /// Advances level-set particle positions and orientations using their current device velocities.
    void launchIntegrateParticlePoses(LevelSetParticleStorage& particles, Real timeStep, cudaStream_t stream);
} // namespace fundem
