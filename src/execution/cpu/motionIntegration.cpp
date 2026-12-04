/// @file motionIntegration.cpp
#include "motionIntegration.h"

#include "execution/sharedCore/motionFunction.h"

#include <cstddef>

namespace fundem
{
    void launchIntegrateParticleVelocities(SphereStorage& particles, const Vec3& gravity, Real timeStep)
    {
        const std::size_t particleCount = particles.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(particleCount >= 1024)
#endif
        for (std::size_t particleIndex = 0; particleIndex < particleCount; ++particleIndex)
        {
            Sphere& particle = particles.host(particleIndex);
            if (particle.inverseMass() == 0)
            {
                continue;
            }
            integrateLinearVelocity(particle.*PointMass::k_velocityMember, particle.force(), gravity,
                                    particle.inverseMass(), timeStep);
            integrateAngularVelocity(particle.*RigidBody::k_angularVelocityMember, particle.torque(),
                                     particle.orientation(), particle.inertiaTensor(), particle.inverseInertiaTensor(),
                                     timeStep);
        }
    }

    void launchIntegrateParticleVelocities(LevelSetParticleStorage& particles, const Vec3& gravity, Real timeStep)
    {
        const std::size_t particleCount = particles.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(particleCount >= 1024)
#endif
        for (std::size_t particleIndex = 0; particleIndex < particleCount; ++particleIndex)
        {
            LevelSetParticle& particle = particles.host(particleIndex);
            if (particle.inverseMass() == 0)
            {
                continue;
            }
            integrateLinearVelocity(particle.*PointMass::k_velocityMember, particle.force(), gravity,
                                    particle.inverseMass(), timeStep);
            integrateAngularVelocity(particle.*RigidBody::k_angularVelocityMember, particle.torque(),
                                     particle.orientation(), particle.inertiaTensor(), particle.inverseInertiaTensor(),
                                     timeStep);
        }
    }

    void launchIntegrateParticlePoses(SphereStorage& particles, Real timeStep)
    {
        const std::size_t particleCount = particles.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(particleCount >= 1024)
#endif
        for (std::size_t particleIndex = 0; particleIndex < particleCount; ++particleIndex)
        {
            Sphere& particle = particles.host(particleIndex);
            integratePosition(particle.*PointMass::k_positionMember, particle.velocity(), timeStep);
            integrateOrientation(
                particle.*RigidBody::k_orientationMember, particle.*RigidBody::k_angularVelocityMember,
                particle.inertiaTensor(), particle.inverseInertiaTensor(), timeStep);
        }
    }

    void launchIntegrateParticlePoses(LevelSetParticleStorage& particles, Real timeStep)
    {
        const std::size_t particleCount = particles.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(particleCount >= 1024)
#endif
        for (std::size_t particleIndex = 0; particleIndex < particleCount; ++particleIndex)
        {
            LevelSetParticle& particle = particles.host(particleIndex);
            integratePosition(particle.*PointMass::k_positionMember, particle.velocity(), timeStep);
            integrateOrientation(
                particle.*RigidBody::k_orientationMember, particle.*RigidBody::k_angularVelocityMember,
                particle.inertiaTensor(), particle.inverseInertiaTensor(), timeStep);
        }
    }
} // namespace fundem
