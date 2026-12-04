/// @file geometryGpu.cu
#include "../CudaTestStream.h"
#include "geometry/types/LevelSetGeometry.h"
#include "geometry/types/SignedDistance.h"
#include "geometry/types/SurfaceNode.h"
#include "geometry/types/SurfaceTriangle.h"

#include <cuda/std/array>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace
{
    using namespace fundem;

    __global__ void checkGeometryRecordsKernel(
        LevelSetGeometry geometry,
        cuda::std::array<SignedDistance, 25> samples,
        cuda::std::array<SurfaceNode, 5> nodes,
        cuda::std::array<SurfaceTriangle, 4> triangles,
        int* testPassed)
    {
        *testPassed = 0;
        if (geometry.signedDistanceOffset() != 1 || geometry.surfaceNodeOffset() != 2 ||
            geometry.surfaceTriangleOffset() != 3)
        {
            return;
        }
        const auto& localIndices = triangles[geometry.surfaceTriangleOffset()].nodeIndices();
        if (localIndices[0] != 2 || localIndices[1] != 0 || localIndices[2] != 1)
        {
            return;
        }
        const SurfaceNode& firstVertex = nodes[geometry.surfaceNodeOffset() + localIndices[0]];
        const bool gridMatches = geometry.gridOrigin() == Vec3{2, -3, 1} && geometry.inverseGridSpacing() == 4 &&
            geometry.gridNodeCountsPerAxis()[0] == 2 && geometry.gridNodeCountsPerAxis()[1] == 4 &&
            geometry.gridNodeCountsPerAxis()[2] == 3;
        const bool shapeMatches = geometry.boundingRadius() == 5 && geometry.volume() == 12 &&
            geometry.unitDensityInertiaTensor() == Mat3::diagonal({2, 3, 4});
        const bool distancesMatch = samples[geometry.signedDistanceOffset()].value() == -0.75 &&
            samples[geometry.signedDistanceOffset() + 23].value() == 1.25;
        *testPassed = gridMatches && shapeMatches && distancesMatch &&
            firstVertex.localPosition() == Vec3{0, 3, 4} && firstVertex.area() == 0.5;
    }

    void requireCuda(cudaError_t cudaStatus, const char* operation)
    {
        if (cudaStatus != cudaSuccess)
        {
            std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(cudaStatus));
            std::exit(EXIT_FAILURE);
        }
    }
}

int main()
{
    using namespace fundem;
    const test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    LevelSetGeometry geometry;
    cuda::std::array<SignedDistance, 25> samples{};
    cuda::std::array<SurfaceNode, 5> nodes{};
    cuda::std::array<SurfaceTriangle, 4> triangles{};
    geometry.setUnitDensityInertiaTensor(Mat3::diagonal({2, 3, 4}));
    geometry.setVolume(12);
    geometry.setGrid({2, -3, 1}, {2, 4, 3}, 0.25);
    geometry.setBoundingRadius(5);
    geometry.setSignedDistanceOffset(1);
    geometry.setSurfaceNodeOffset(2);
    geometry.setSurfaceTriangleOffset(3);
    samples[1].setValue(-0.75);
    samples[24].setValue(1.25);
    triangles[3].setNodeIndices({2, 0, 1});
    nodes[4].setLocalPosition({0, 3, 4});
    nodes[4].setArea(0.5);
    int* deviceTestPassed = nullptr;
    requireCuda(cudaMallocAsync(&deviceTestPassed, sizeof(int), stream), "allocate test result");
    checkGeometryRecordsKernel<<<1, 1, 0, stream>>>(geometry, samples, nodes, triangles, deviceTestPassed);
    requireCuda(cudaGetLastError(), "launch geometry test");
    int testPassed = 0;
    requireCuda(cudaMemcpyAsync(&testPassed, deviceTestPassed, sizeof(testPassed), cudaMemcpyDeviceToHost, stream),
                "read result");
    requireCuda(cudaStreamSynchronize(stream), "finish result transfer");
    requireCuda(cudaFreeAsync(deviceTestPassed, stream), "free test result");
    if (!testPassed)
    {
        std::fprintf(stderr, "Device geometry records did not match the host values\n");
        return 1;
    }
}
