/// @file particleGpu.cu
#include "../CudaTestStream.h"
#include "data/HostDeviceStorage.h"
#include "geometry/storage/GeometryStorage.h"
#include "geometry/types/GeometryInput.h"
#include "geometry/types/SignedDistance.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "material/types/ParticleMaterial.h"
#include "math/Constants.h"
#include "math/Mat3.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"
#include "particle/types/LevelSetParticle.h"
#include "particle/types/Sphere.h"

#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdio>
#include <vector>

namespace
{
    using namespace fundem;
    using Storage = HostDeviceStorage<Sphere>;
    using LevelSetStorage = HostDeviceStorage<LevelSetParticle>;

    __global__ void checkLevelSetFieldsKernel(LevelSetStorage::DeviceView fields)
    {
        const std::size_t particleIndex = threadIdx.x;
        if (particleIndex >= fields.size)
        {
            return;
        }
        const Real density = static_cast<Real>(particleIndex + 1);
        const int particleMaterialIndex = static_cast<int>(particleIndex);
        const bool fieldsMatch = fields.get<LevelSetParticle::GeometryIndexField>(particleIndex) == 0 &&
            fields.get<LevelSetParticle::ParticleMaterialIndexField>(particleIndex) == particleMaterialIndex &&
            fields.get<LevelSetParticle::InverseMassField>(particleIndex) == 1 / (2 * density) &&
            fields.get<LevelSetParticle::InertiaTensorField>(particleIndex) == Mat3::diagonal({2, 3, 4}) * density;
        fields.get<LevelSetParticle::ParticleMaterialIndexField>(particleIndex) = fieldsMatch ? particleMaterialIndex + 2 : -1;
    }

    bool launchCheckLevelSetTransfer(cudaStream_t stream)
    {
        GeometryInput geometryInput;
        geometryInput.setGrid({}, {2, 2, 2}, 1);
        geometryInput.setVolume(2);
        geometryInput.setUnitDensityInertiaTensor(Mat3::diagonal({2, 3, 4}));
        geometryInput.setSignedDistances(std::vector<SignedDistance>(8));
        GeometryStorage geometries;
        const int geometryIndex = geometries.add(geometryInput);
        ParticleMaterialStorage particleMaterials(4);
        for (std::size_t particleMaterialIndex = 0; particleMaterialIndex < particleMaterials.size(); ++particleMaterialIndex)
        {
            ParticleMaterial& particleMaterial = particleMaterials.host(particleMaterialIndex);
            const Real density = static_cast<Real>(1 + particleMaterialIndex % 2);
            particleMaterial.setDensity(density);
            particleMaterial.setYoungModulus(1.0e9);
        }
        LevelSetStorage particles(2);
        for (std::size_t particleIndex = 0; particleIndex < particles.size(); ++particleIndex)
        {
            const int particleMaterialIndex = static_cast<int>(particleIndex) + 2;
            particles.host(particleIndex).setGeometryAndParticleMaterialIndices(geometries, particleMaterials, geometryIndex,
                                                                        particleMaterialIndex);
        }
        particles.upload(stream);
        for (std::size_t particleIndex = 0; particleIndex < particles.size(); ++particleIndex)
        {
            LevelSetParticle& particle = particles.host(particleIndex);
            particle.setGeometryAndParticleMaterialIndices(geometries, particleMaterials, geometryIndex, static_cast<int>(particleIndex));
            particle.setInfiniteMass();
        }
        particles.upload<LevelSetParticle::ParticleMaterialIndexField>(stream);
        checkLevelSetFieldsKernel<<<1, 32, 0, stream>>>(particles.device());
        if (cudaGetLastError() != cudaSuccess)
        {
            return false;
        }
        particles.download<LevelSetParticle::ParticleMaterialIndexField>(stream);
        for (std::size_t particleIndex = 0; particleIndex < particles.size(); ++particleIndex)
        {
            const LevelSetParticle& particle = particles.host(particleIndex);
            if (particle.particleMaterialIndex() != static_cast<int>(particleIndex) + 2 || particle.inverseMass() != 0)
            {
                return false;
            }
        }
        return true;
    }

    __global__ void checkSphereFieldsKernel(Storage::DeviceView fields)
    {
        const std::size_t sphereIndex = blockIdx.x * blockDim.x + threadIdx.x;
        if (sphereIndex >= fields.size)
        {
            return;
        }
        const Real expectedRadius = static_cast<Real>(sphereIndex + 1);
        // The test density of 3/(4 pi) gives each sphere a mass equal to its radius cubed.
        const Real expectedMass = expectedRadius * expectedRadius * expectedRadius;
        const Mat3 expectedInertiaTensor = Mat3::identity() * (0.4 * expectedMass * expectedRadius * expectedRadius);
        const bool fieldsMatchExpectedValues =
            fields.get<Sphere::PositionField>(sphereIndex) == Vec3{expectedRadius, 2, 3} &&
            fields.get<Sphere::VelocityField>(sphereIndex) == Vec3{4, expectedRadius, 6} &&
            fields.get<Sphere::ForceField>(sphereIndex) == Vec3{7, 8, expectedRadius} &&
            isNearlyEqual(fields.get<Sphere::InverseMassField>(sphereIndex), 1 / expectedMass) &&
            fields.get<Sphere::OrientationField>(sphereIndex) == Quaternion{0, 0, 1, 0} &&
            fields.get<Sphere::AngularVelocityField>(sphereIndex) == Vec3{expectedRadius, 9, 10} &&
            fields.get<Sphere::TorqueField>(sphereIndex) == Vec3{11, expectedRadius, 12} &&
            isNearlyEqual(fields.get<Sphere::InertiaTensorField>(sphereIndex), expectedInertiaTensor) &&
            isNearlyEqual(fields.get<Sphere::InverseInertiaTensorField>(sphereIndex) * expectedInertiaTensor,
                        Mat3::identity()) &&
            fields.get<Sphere::RadiusField>(sphereIndex) == expectedRadius &&
            fields.get<Sphere::ParticleMaterialIndexField>(sphereIndex) == static_cast<int>(sphereIndex);
        fields.get<Sphere::ParticleMaterialIndexField>(sphereIndex) =
            fieldsMatchExpectedValues ? static_cast<int>((sphereIndex + 1) % fields.size) : -1;
    }

    // Corrupt one field in each of the first four rows. Row 4 is the valid control.
    __global__ void writeValidationCasesKernel(Storage::DeviceView fields)
    {
        fields.get<Sphere::InverseMassField>(0) = -1;
        fields.get<Sphere::OrientationField>(1) = Quaternion::zero();
        fields.get<Sphere::RadiusField>(2) = 0;
        fields.get<Sphere::ParticleMaterialIndexField>(2) = INT_MAX;
        fields.get<Sphere::ParticleMaterialIndexField>(3) = -1;
        fields.get<Sphere::ParticleMaterialIndexField>(4) = 0;
    }
}

int main()
{
    using namespace fundem;
    const test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    if (!launchCheckLevelSetTransfer(stream))
    {
        std::fprintf(stderr, "Level-set particle field transfer failed\n");
        return 1;
    }
    Storage spheres(5);
    ParticleMaterialStorage particleMaterials(spheres.size());
    for (std::size_t particleMaterialIndex = 0; particleMaterialIndex < particleMaterials.size(); ++particleMaterialIndex)
    {
        ParticleMaterial& particleMaterial = particleMaterials.host(particleMaterialIndex);
        particleMaterial.setDensity(3 / (4 * k_pi));
        particleMaterial.setYoungModulus(1.0e9);
    }
    for (std::size_t sphereIndex = 0; sphereIndex < spheres.size(); ++sphereIndex)
    {
        const Real radius = static_cast<Real>(sphereIndex + 1);
        Sphere& sphere = spheres.host(sphereIndex);
        sphere.setPosition({radius, 2, 3});
        sphere.setVelocity({4, radius, 6});
        sphere.setForce({7, 8, radius});
        sphere.setAngularVelocity({radius, 9, 10});
        sphere.setTorque({11, radius, 12});
        const int initialParticleMaterialIndex = static_cast<int>((sphereIndex + 1) % particleMaterials.size());
        sphere.setOrientation({0, 0, 2, 0});
        sphere.setRadiusAndParticleMaterialIndex(particleMaterials, radius, initialParticleMaterialIndex);
    }
    spheres.upload(stream);
    for (std::size_t sphereIndex = 0; sphereIndex < spheres.size(); ++sphereIndex)
    {
        Sphere& sphere = spheres.host(sphereIndex);
        sphere.setForce(Vec3::zero());
        sphere.setRadiusAndParticleMaterialIndex(particleMaterials, sphere.radius(), static_cast<int>(sphereIndex));
    }
    spheres.upload<Sphere::ParticleMaterialIndexField>(stream);
    checkSphereFieldsKernel<<<1, 32, 0, stream>>>(spheres.device());
    const auto launchStatus = cudaGetLastError();
    if (launchStatus != cudaSuccess)
    {
        std::fprintf(stderr, "checkSphereFieldsKernel: %s\n", cudaGetErrorString(launchStatus));
        return 1;
    }
    spheres.download<Sphere::ParticleMaterialIndexField>(stream);
    for (std::size_t sphereIndex = 0; sphereIndex < spheres.size(); ++sphereIndex)
    {
        if (spheres.host(sphereIndex).particleMaterialIndex() != static_cast<int>((sphereIndex + 1) % particleMaterials.size()) ||
            spheres.host(sphereIndex).force() != Vec3::zero())
        {
            std::fprintf(stderr, "Sphere %zu field round trip failed\n", sphereIndex);
            return 1;
        }
    }

    writeValidationCasesKernel<<<1, 1, 0, stream>>>(spheres.device());
    const auto validationLaunchStatus = cudaGetLastError();
    if (validationLaunchStatus != cudaSuccess)
    {
        std::fprintf(stderr, "writeValidationCasesKernel: %s\n", cudaGetErrorString(validationLaunchStatus));
        return 1;
    }
    spheres.download<Sphere::ParticleMaterialIndexField>(stream);
    if (spheres.host(2).particleMaterialIndex() != INT_MAX || !spheres.host(2).isValid() ||
        spheres.host(3).particleMaterialIndex() != -1 || spheres.host(3).isValid() ||
        spheres.host(4).particleMaterialIndex() != 0 || !spheres.host(4).isValid())
    {
        std::fprintf(stderr, "Unexpected sphere validity after downloading particle material indices\n");
        return 1;
    }

    spheres.download<Sphere::InverseMassField, Sphere::OrientationField, Sphere::RadiusField>(stream);
    for (std::size_t sphereIndex = 0; sphereIndex < spheres.size(); ++sphereIndex)
    {
        const Sphere& sphere = spheres.host(sphereIndex);
        if (sphere.PointMass::isValid() != (sphereIndex != 0) ||
            sphere.RigidBody::isValid() != (sphereIndex >= 2) ||
            sphere.isValid() != (sphereIndex == 4))
        {
            std::fprintf(stderr, "Unexpected layer validity for sphere %zu\n", sphereIndex);
            return 1;
        }
    }
}
