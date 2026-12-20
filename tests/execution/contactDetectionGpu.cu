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
        results[1] = test::checkSdfCellBoundaries();
        results[2] = test::checkLevelSetDetection();
        const auto sampledGeometry = storage.geometries_.row(1);
        int sdfCornerNodeIndices[8]{};
        Vec3 nearestSdfGridNodeOffset;
        const Real inverseSdfGridSpacing = sampledGeometry.get<LevelSetGeometry::InverseGridSpacingField>();
        if (!findSdfInterpolationCell(sdfCornerNodeIndices,
                                      nearestSdfGridNodeOffset,
                                      {2.625, -2.75, 5.125},
                                      sampledGeometry.get<LevelSetGeometry::GridOriginField>(),
                                      sampledGeometry.get<LevelSetGeometry::GridNodeCountsPerAxisField>(),
                                      sampledGeometry.get<LevelSetGeometry::GridSpacingField>(),
                                      inverseSdfGridSpacing))
        {
            results[3] = __LINE__;
            return;
        }
        Real sdfCornerSignedDistances[8];
        const int signedDistanceOffset = sampledGeometry.get<LevelSetGeometry::SignedDistanceOffsetField>();
        for (int sdfCornerIndex = 0; sdfCornerIndex < 8; ++sdfCornerIndex)
        {
            sdfCornerSignedDistances[sdfCornerIndex] =
                storage.signedDistances_.data_[signedDistanceOffset + sdfCornerNodeIndices[sdfCornerIndex]];
        }
        results[3] =
            test::checkTrilinearContact(nearestSdfGridNodeOffset, sdfCornerSignedDistances, inverseSdfGridSpacing);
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
    test::addDetectionSdfGrids(storage);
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
