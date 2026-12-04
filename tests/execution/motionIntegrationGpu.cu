/// @file motionIntegrationGpu.cu
#include "../CudaTestStream.h"
#include "MotionIntegrationCases.h"

#include "data/HostDeviceStorage.h"

#include <cuda_runtime.h>

#include <stdexcept>

namespace
{
    using namespace fundem;

    void checkCuda(cudaError_t status)
    {
        if (status != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }

    template <class t_particle>
    __global__ void updateMotionRowKernel(
        typename HostDeviceStorage<t_particle>::DeviceView particles,
        Vec3 gravity,
        test::MotionStage stage,
        Real timeStep)
    {
        const auto row = particles.row(1);
        auto& velocity = row.template get<PointMass::VelocityField>();
        if (stage == test::MotionStage::Velocity)
        {
            integrateLinearVelocity(velocity, row.template get<PointMass::ForceField>(), gravity,
                                    row.template get<PointMass::InverseMassField>(), timeStep);
            if constexpr (std::is_base_of_v<RigidBody, t_particle>)
            {
                integrateAngularVelocity(row.template get<RigidBody::AngularVelocityField>(),
                                         row.template get<RigidBody::TorqueField>(),
                                         row.template get<RigidBody::OrientationField>(),
                                         row.template get<RigidBody::InertiaTensorField>(),
                                         row.template get<RigidBody::InverseInertiaTensorField>(), timeStep);
            }
        }
        else
        {
            integratePosition(row.template get<PointMass::PositionField>(), velocity, timeStep);
            if constexpr (std::is_base_of_v<RigidBody, t_particle>)
            {
                integrateOrientation(
                    row.template get<RigidBody::OrientationField>(),
                    row.template get<RigidBody::AngularVelocityField>(),
                    row.template get<RigidBody::InertiaTensorField>(),
                    row.template get<RigidBody::InverseInertiaTensorField>(), timeStep);
            }
        }
    }

    template <class t_particle>
    auto makeMotionStepLauncher(HostDeviceStorage<t_particle>& particles, cudaStream_t stream)
    {
        const Vec3 neighborPosition{17, 18, 19};
        if constexpr (std::is_same_v<t_particle, PointMass>)
        {
            particles.host(0).setMass(1);
        }
        else
        {
            static_cast<RigidBody&>(particles.host(0)).setMassAndInertia(Mat3::identity(), 1);
        }
        particles.host(0).setPosition(neighborPosition);
        particles.host(0).setVelocity(Vec3::unitX());
        return [&particles, stream, neighborPosition](
            t_particle& particle,
            const Vec3& gravity,
            test::MotionStage stage,
            Real timeStep)
        {
            particles.host(1) = particle;
            particles.upload(stream);
            updateMotionRowKernel<t_particle><<<1, 1, 0, stream>>>(particles.device(), gravity, stage, timeStep);
            checkCuda(cudaGetLastError());
            particles.download(stream);

            auto expected = particle;
            test::applyHostMotionStage(expected, gravity, stage, timeStep);
            particle = particles.host(1);
            test::checkMotion(particle.position(), expected.position(), "device position");
            test::checkMotion(particle.velocity(), expected.velocity(), "device velocity");
            test::checkMotion(particle.force(), expected.force(), "device accumulated force");
            if constexpr (!std::is_same_v<t_particle, PointMass>)
            {
                test::checkMotion(particle.orientation(), expected.orientation(), "device orientation");
                test::checkMotion(particle.angularVelocity(), expected.angularVelocity(), "device angular velocity");
                test::checkMotion(particle.torque(), expected.torque(), "device accumulated torque");
            }
            test::checkMotion(particles.host(0).position(), neighborPosition, "neighbor row position");
            test::checkMotion(particles.host(0).velocity(), Vec3::unitX(), "neighbor row velocity");
        };
    }
}

int main()
{
    using namespace fundem;
    test::CudaTestStream testStream;
    cudaStream_t stream = testStream.get();
    HostDeviceStorage<PointMass> points(2);
    HostDeviceStorage<Sphere> spheres(2);
    HostDeviceStorage<LevelSetParticle> particles(2);
    test::checkPointMassMotion(makeMotionStepLauncher(points, stream));
    test::checkSphereMotion(makeMotionStepLauncher(spheres, stream));
    test::checkRigidBodyMotion(makeMotionStepLauncher(particles, stream));
}
