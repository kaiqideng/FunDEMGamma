/// @file contactDetectionGpu.cu
#include "../CudaTestStream.h"
#include "ContactDetectionCases.h"

#include <cuda_runtime.h>

#include <stdexcept>

namespace
{
    using namespace fundem;

    __global__ void checkDetectionKernel(GeometryStorage::DeviceView storage, int* results)
    {
        results[0] = test::checkSphereDetection();
        results[1] = test::checkCellBoundaries();
        results[2] = test::checkLevelSetDetection();
        const auto grid = storage.geometries.row(1);
        int corners[8]{};
        Vec3 nodeOffset;
        const Real inverseSpacing = grid.get<LevelSetGeometry::InverseGridSpacingField>();
        if (!findLevelSetCell(corners, nodeOffset, {2.625, -2.75, 5.125}, grid.get<LevelSetGeometry::GridOriginField>(),
                              grid.get<LevelSetGeometry::GridNodeCountsPerAxisField>(),
                              grid.get<LevelSetGeometry::GridSpacingField>(), inverseSpacing))
        {
            results[3] = __LINE__;
            return;
        }
        Real distances[8];
        const int offset = grid.get<LevelSetGeometry::SignedDistanceOffsetField>();
        for (int cornerIndex = 0; cornerIndex < 8; ++cornerIndex)
        {
            distances[cornerIndex] = storage.signedDistances.get<SignedDistance::ValueField>(offset + corners[cornerIndex]);
        }
        results[3] = test::checkTrilinearContact(nodeOffset, distances, inverseSpacing);
    }

    void requireCuda(cudaError_t status)
    {
        if (status != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }
}

int main()
{
    using namespace fundem;
    const test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    GeometryStorage storage;
    test::addDetectionGrids(storage);
    storage.upload(stream);

    int results[4]{};
    int* deviceResults{};
    requireCuda(cudaMallocAsync(&deviceResults, sizeof(results), stream));
    checkDetectionKernel<<<1, 1, 0, stream>>>(storage.device(), deviceResults);
    requireCuda(cudaGetLastError());
    requireCuda(cudaMemcpyAsync(results, deviceResults, sizeof(results), cudaMemcpyDeviceToHost, stream));
    requireCuda(cudaFreeAsync(deviceResults, stream));
    requireCuda(cudaStreamSynchronize(stream));
    for (int result : results)
    {
        if (result != 0)
        {
            return test::reportDetectionResult(result);
        }
    }
    return 0;
}
