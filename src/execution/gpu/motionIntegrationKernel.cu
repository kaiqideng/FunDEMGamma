/// @file motionIntegrationKernel.cu
#include "motionIntegrationKernel.h"

#include "execution/sharedCore/motionFunction.h"

#include <cstddef>

namespace fundem
{
    namespace
    {
        constexpr unsigned k_threadsPerBlock{128};

        /// Advances one device particle's velocities, preserving both for infinite mass.
        /// @tparam t_particleView Device view of the velocity, load and inertia fields.
        template <class t_particleView>
        __global__ void integrateParticleVelocitiesKernel(t_particleView particles, Vec3 gravity, Real timeStep)
        {
            const std::size_t particleIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (particleIndex >= particles.size_)
            {
                return;
            }
            const auto particle = particles.row(particleIndex);
            const Real inverseMass = particle.template get<PointMass::InverseMassField>();
            if (inverseMass == 0)
            {
                return;
            }
            integrateLinearVelocity(
                particle.template get<PointMass::VelocityField>(), particle.template get<PointMass::ForceField>(),
                gravity, inverseMass, timeStep);
            integrateAngularVelocity(
                particle.template get<RigidBody::AngularVelocityField>(), particle.template get<RigidBody::TorqueField>(),
                particle.template get<RigidBody::OrientationField>(), particle.template get<RigidBody::InertiaTensorField>(),
                particle.template get<RigidBody::InverseInertiaTensorField>(), timeStep);
        }

        /// Advances one device particle's pose and carries angular momentum through the drift.
        /// @tparam t_particleView Device view of the pose, velocities and inertia fields.
        template <class t_particleView>
        __global__ void integrateParticlePosesKernel(t_particleView particles, Real timeStep)
        {
            const std::size_t particleIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (particleIndex >= particles.size_)
            {
                return;
            }
            const auto particle = particles.row(particleIndex);
            integratePosition(
                particle.template get<PointMass::PositionField>(),
                particle.template get<PointMass::VelocityField>(), timeStep);
            integrateOrientation(
                particle.template get<RigidBody::OrientationField>(),
                particle.template get<RigidBody::AngularVelocityField>(),
                particle.template get<RigidBody::InertiaTensorField>(),
                particle.template get<RigidBody::InverseInertiaTensorField>(), timeStep);
        }
    } // namespace

    void launchIntegrateParticleVelocities(
        SphereStorage& particles,
        const Vec3& gravity,
        Real timeStep,
        cudaStream_t stream)
    {
        const auto deviceParticles = particles.device<PointMass::VelocityField, PointMass::ForceField,
            PointMass::InverseMassField, RigidBody::AngularVelocityField, RigidBody::TorqueField,
            RigidBody::OrientationField, RigidBody::InertiaTensorField, RigidBody::InverseInertiaTensorField>();
        if (deviceParticles.size_ == 0)
        {
            return;
        }
        const auto blockCount =
            static_cast<unsigned>((deviceParticles.size_ + k_threadsPerBlock - 1) / k_threadsPerBlock);
        integrateParticleVelocitiesKernel<<<blockCount, k_threadsPerBlock, 0, stream>>>(
            deviceParticles, gravity, timeStep);
    }

    void launchIntegrateParticleVelocities(
        LevelSetParticleStorage& particles,
        const Vec3& gravity,
        Real timeStep,
        cudaStream_t stream)
    {
        const auto deviceParticles = particles.device<PointMass::VelocityField, PointMass::ForceField,
            PointMass::InverseMassField, RigidBody::AngularVelocityField, RigidBody::TorqueField,
            RigidBody::OrientationField, RigidBody::InertiaTensorField, RigidBody::InverseInertiaTensorField>();
        if (deviceParticles.size_ == 0)
        {
            return;
        }
        const auto blockCount =
            static_cast<unsigned>((deviceParticles.size_ + k_threadsPerBlock - 1) / k_threadsPerBlock);
        integrateParticleVelocitiesKernel<<<blockCount, k_threadsPerBlock, 0, stream>>>(
            deviceParticles, gravity, timeStep);
    }

    void launchIntegrateParticlePoses(SphereStorage& particles, Real timeStep, cudaStream_t stream)
    {
        const auto deviceParticles = particles.device<PointMass::PositionField, PointMass::VelocityField,
            RigidBody::OrientationField, RigidBody::AngularVelocityField,
            RigidBody::InertiaTensorField, RigidBody::InverseInertiaTensorField>();
        if (deviceParticles.size_ == 0)
        {
            return;
        }
        const auto blockCount =
            static_cast<unsigned>((deviceParticles.size_ + k_threadsPerBlock - 1) / k_threadsPerBlock);
        integrateParticlePosesKernel<<<blockCount, k_threadsPerBlock, 0, stream>>>(deviceParticles, timeStep);
    }

    void launchIntegrateParticlePoses(LevelSetParticleStorage& particles, Real timeStep, cudaStream_t stream)
    {
        const auto deviceParticles = particles.device<PointMass::PositionField, PointMass::VelocityField,
            RigidBody::OrientationField, RigidBody::AngularVelocityField,
            RigidBody::InertiaTensorField, RigidBody::InverseInertiaTensorField>();
        if (deviceParticles.size_ == 0)
        {
            return;
        }
        const auto blockCount =
            static_cast<unsigned>((deviceParticles.size_ + k_threadsPerBlock - 1) / k_threadsPerBlock);
        integrateParticlePosesKernel<<<blockCount, k_threadsPerBlock, 0, stream>>>(deviceParticles, timeStep);
    }
} // namespace fundem
