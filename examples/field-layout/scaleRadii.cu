/// @file scaleRadii.cu
#include "data/HostDeviceStorage.h"
#include "math/Constants.h"
#include "particle/types/Sphere.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <iostream>
#include <memory>
#include <type_traits>

namespace
{
    using SphereStorage = fundem::HostDeviceStorage<fundem::Sphere>;
    using RadiusField = fundem::Sphere::RadiusField;

    __global__ void scaleRadiiKernel(SphereStorage::FieldView<RadiusField> spheres, fundem::Real radiusScale)
    {
        const std::size_t sphereIndex = blockIdx.x * blockDim.x + threadIdx.x;
        if (sphereIndex < spheres.size_)
        {
            spheres.get<RadiusField>(sphereIndex) *= radiusScale;
        }
    }
}

int main()
{
    cudaStream_t stream = nullptr;
    const auto status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status != cudaSuccess)
    {
        std::cerr << cudaGetErrorString(status) << '\n';
        return 1;
    }
    const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>
        streamOwner(stream, &cudaStreamDestroy);

    // The example scales the geometry of infinite-mass spheres.
    SphereStorage spheres(2);
    spheres.host<RadiusField>(0) = 0.003;
    spheres.host<RadiusField>(1) = 0.005;
    spheres.upload(stream);

    scaleRadiiKernel<<<1, 32, 0, stream>>>(spheres.device<RadiusField>(), 2.0);
    const auto launchStatus = cudaGetLastError();
    if (launchStatus != cudaSuccess)
    {
        std::cerr << cudaGetErrorString(launchStatus) << '\n';
        return 1;
    }
    spheres.download<RadiusField>(stream);

    for (std::size_t sphereIndex = 0; sphereIndex < spheres.size(); ++sphereIndex)
    {
        std::cout << spheres.host<RadiusField>(sphereIndex) << " m\n";
    }
}
