/// @file contactHistoryGpu.cu
#include "../CudaTestStream.h"
#include "data/DeviceLayout.h"
#include "interaction/storage/LevelSetContactHistoryStorage.h"
#include "interaction/storage/SphereRelatedContactHistoryStorage.h"
#include "math/Vec3.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <type_traits>

namespace
{
    using namespace fundem;
    using SphereHistory = SphereRelatedContactHistory;
    using NodalHistory = LevelSetContactHistory;

    static_assert(std::is_same_v<SphereHistory::Layout, DeviceLayout<SphereHistory::SlaveParticleIndexField,
                  SphereHistory::SlidingSpringDeformationField, SphereHistory::RollingSpringDeformationField,
                  SphereHistory::TorsionalSpringDeformationField, SphereHistory::NormalField>>);
    static_assert(std::is_same_v<NodalHistory::Layout, DeviceLayout<NodalHistory::SlaveParticleIndexField,
                  NodalHistory::TangentialSpringDeformationField>>);

    __global__ void updateHistoryKernel(
        SphereRelatedContactHistoryStorage::DeviceView spheres,
        LevelSetContactHistoryStorage::DeviceView nodes)
    {
        if (spheres.get<SphereHistory::SlaveParticleIndexField>(0) == 5 &&
            spheres.get<SphereHistory::SlidingSpringDeformationField>(0) == Vec3::unitX() &&
            spheres.get<SphereHistory::RollingSpringDeformationField>(0) == Vec3::unitY() &&
            spheres.get<SphereHistory::TorsionalSpringDeformationField>(0) == Vec3::unitZ() &&
            spheres.get<SphereHistory::NormalField>(0) == Vec3::unitZ())
        {
            spheres.get<SphereHistory::RollingSpringDeformationField>(0) = {4, 5, 6};
        }
        if (nodes.get<NodalHistory::SlaveParticleIndexField>(0) == 7 &&
            nodes.get<NodalHistory::TangentialSpringDeformationField>(0) == Vec3::unitZ())
        {
            nodes.get<NodalHistory::TangentialSpringDeformationField>(0) = {7, 8, 9};
        }
    }
}

int main()
{
    const fundem::test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    SphereRelatedContactHistoryStorage spheres(1);
    LevelSetContactHistoryStorage nodes(1);
    auto& sphere = spheres.host(0);
    auto& node = nodes.host(0);
    sphere.setSlaveParticleIndex(5);
    sphere.setSlidingSpringDeformation(Vec3::unitX());
    sphere.setRollingSpringDeformation(Vec3::unitY());
    sphere.setTorsionalSpringDeformation(Vec3::unitZ());
    sphere.setNormal(Vec3::unitZ());
    node.setSlaveParticleIndex(7);
    spheres.upload(stream);
    nodes.upload(stream);
    sphere.setSlaveParticleIndex(8);
    node.setSlaveParticleIndex(9);
    node.setTangentialSpringDeformation(Vec3::unitZ());
    nodes.upload<NodalHistory::TangentialSpringDeformationField>(stream);

    updateHistoryKernel<<<1, 1, 0, stream>>>(spheres.device(), nodes.device());
    const cudaError_t launchStatus = cudaGetLastError();
    if (launchStatus != cudaSuccess)
    {
        std::fprintf(stderr, "History kernel launch failed: %s\n", cudaGetErrorString(launchStatus));
        return 1;
    }
    spheres.download<SphereHistory::RollingSpringDeformationField>(stream);
    nodes.download<NodalHistory::TangentialSpringDeformationField>(stream);
    if (sphere.rollingSpringDeformation() != Vec3{4, 5, 6} || sphere.slaveParticleIndex() != 8 ||
        node.tangentialSpringDeformation() != Vec3{7, 8, 9} || node.slaveParticleIndex() != 9)
    {
        std::fprintf(stderr, "Contact history field transfer failed\n");
        return 1;
    }
}
