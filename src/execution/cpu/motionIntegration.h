/// @file motionIntegration.h
#pragma once

#include "math/Constants.h"
#include "math/Vec3.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

namespace fundem
{
    /// Advances sphere velocities from the current world loads and gravity. Fixed spheres retain their prescribed velocities.
    /// @param timeStep Velocity integration interval [s].
    void launchIntegrateParticleVelocities(SphereStorage& particles, const Vec3& gravity, Real timeStep);

    /// Advances level-set linear and angular velocities. Fixed particles retain their prescribed velocities.
    /// @param timeStep Velocity integration interval [s].
    void launchIntegrateParticleVelocities(LevelSetParticleStorage& particles, const Vec3& gravity, Real timeStep);

    /// Advances sphere centres and orientations with their current velocities, including prescribed motion.
    /// @param timeStep Pose integration interval [s].
    void launchIntegrateParticlePoses(SphereStorage& particles, Real timeStep);

    /// Advances level-set centres and orientations with their current velocities, including prescribed motion.
    /// @param timeStep Pose integration interval [s].
    void launchIntegrateParticlePoses(LevelSetParticleStorage& particles, Real timeStep);
} // namespace fundem
