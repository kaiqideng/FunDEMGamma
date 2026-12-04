/// @file geometryStorageGpu.cu
#include "../CudaTestStream.h"
#include "geometry/storage/GeometryStorage.h"
#include "geometry/types/GeometryInput.h"
#include "geometry/types/LevelSetGeometry.h"
#include "geometry/types/SignedDistance.h"
#include "geometry/types/SurfaceNode.h"
#include "geometry/types/SurfaceTriangle.h"
#include "math/Constants.h"
#include "math/Mat3.h"
#include "math/Vec3.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{
    using namespace fundem;

    void require(bool success, const char* description)
    {
        if (!success)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }

    void requireCuda(cudaError_t status, const char* description)
    {
        if (status != cudaSuccess)
        {
            std::fprintf(stderr, "%s failed: %s\n", description, cudaGetErrorString(status));
            std::exit(EXIT_FAILURE);
        }
    }

    void expectUploadRequired(const GeometryStorage& storage)
    {
        try
        {
            storage.device();
        }
        catch (const std::logic_error&)
        {
            return;
        }
        require(false, "device view should require a full upload");
    }

    void addTestGeometry(GeometryStorage& storage, int geometryIndex)
    {
        GeometryInput geometry;
        const int nodeCountX = 2 + geometryIndex;
        const Real marker = 10 * (1 + geometryIndex);
        geometry.setGrid({marker, 0, 0}, {nodeCountX, 2, 2}, 0.5);
        geometry.setVolume(marker);
        geometry.setUnitDensityInertiaTensor(Mat3::identity() * marker);
        std::vector<SignedDistance> samples(nodeCountX * 4);
        for (std::size_t sampleIndex = 0; sampleIndex < samples.size(); ++sampleIndex)
        {
            samples[sampleIndex].setValue(marker - sampleIndex);
        }
        std::vector<SurfaceNode> nodes(3 + geometryIndex);
        for (std::size_t nodeIndex = 0; nodeIndex < nodes.size(); ++nodeIndex)
        {
            const Real coordinateScale = marker + nodeIndex;
            nodes[nodeIndex].setLocalPosition({3 * coordinateScale, 0, 4 * coordinateScale});
            nodes[nodeIndex].setArea(marker + nodeIndex);
        }
        std::vector<SurfaceTriangle> triangles(1 + geometryIndex);
        for (std::size_t triangleIndex = 0; triangleIndex < triangles.size(); ++triangleIndex)
        {
            triangles[triangleIndex].setNodeIndices({static_cast<int>(triangleIndex) + 2, 0, 1});
        }
        geometry.setSignedDistances(std::move(samples));
        geometry.setSurfaceNodes(std::move(nodes));
        geometry.setSurfaceTriangles(std::move(triangles));
        require(storage.add(geometry) == geometryIndex, "append shape in order");
    }

    __global__ void checkGeometryFieldsKernel(GeometryStorage::DeviceView view, int* results)
    {
        const int geometryIndex = static_cast<int>(threadIdx.x);
        if (static_cast<std::size_t>(geometryIndex) >= view.geometries.size)
        {
            return;
        }
        results[geometryIndex] = 0;
        const auto& gridCounts = view.geometries.get<LevelSetGeometry::GridNodeCountsPerAxisField>(geometryIndex);
        const int distanceOffset = view.geometries.get<LevelSetGeometry::SignedDistanceOffsetField>(geometryIndex);
        const int nodeOffset = view.geometries.get<LevelSetGeometry::SurfaceNodeOffsetField>(geometryIndex);
        const int triangleOffset = view.geometries.get<LevelSetGeometry::SurfaceTriangleOffsetField>(geometryIndex);
        if (gridCounts[0] != 2 + geometryIndex || gridCounts[1] != 2 || gridCounts[2] != 2 ||
            distanceOffset != 8 * geometryIndex || nodeOffset != 3 * geometryIndex || triangleOffset != geometryIndex)
        {
            return;
        }
        const int finalSample = gridCounts[0] * gridCounts[1] * gridCounts[2] - 1;
        const auto& vertices = view.surfaceTriangles.get<SurfaceTriangle::NodeIndicesField>(triangleOffset + geometryIndex);
        static_assert(std::is_same_v<decltype(view.surfaceTriangles.get<SurfaceTriangle::NodeIndicesField>(0)),
                                     const SurfaceTriangle::NodeIndices&>);
        static_assert(std::is_same_v<decltype(view.signedDistances.get<SignedDistance::ValueField>(0)), const Real&>);
        if (vertices[0] != geometryIndex + 2 || vertices[1] != 0 || vertices[2] != 1)
        {
            return;
        }
        const Real marker = 10 * (1 + geometryIndex);
        const int firstVertex = nodeOffset + vertices[0];
        const Real vertexScale = marker + vertices[0];
        const Real surfaceRadius = 5 * (marker + 2 + geometryIndex);
        const Real searchRadius = view.geometries.get<LevelSetGeometry::SearchBoundingRadiusField>(geometryIndex);
        results[geometryIndex] =
            view.geometries.get<LevelSetGeometry::GridOriginField>(geometryIndex) == Vec3{marker, 0, 0} &&
            view.geometries.get<LevelSetGeometry::GridSpacingField>(geometryIndex) == 0.5 &&
            view.geometries.get<LevelSetGeometry::InverseGridSpacingField>(geometryIndex) == 2 &&
            view.geometries.get<LevelSetGeometry::BoundingRadiusField>(geometryIndex) == surfaceRadius &&
            searchRadius > surfaceRadius && isNearlyEqual(searchRadius, surfaceRadius) &&
            view.geometries.get<LevelSetGeometry::VolumeField>(geometryIndex) == marker &&
            view.geometries.get<LevelSetGeometry::UnitDensityInertiaTensorField>(geometryIndex) == Mat3::identity() * marker &&
            view.signedDistances.get<SignedDistance::ValueField>(distanceOffset) == marker &&
            view.signedDistances.get<SignedDistance::ValueField>(distanceOffset + finalSample) == marker - finalSample &&
            view.surfaceNodes.get<SurfaceNode::LocalPositionField>(firstVertex) == Vec3{3 * vertexScale, 0, 4 * vertexScale} &&
            view.surfaceNodes.get<SurfaceNode::AreaField>(firstVertex) == marker + vertices[0];
    }

    void launchCheckUploadedShapes(
        const GeometryStorage& storage,
        std::size_t shapeCount,
        int* deviceResults,
        cudaStream_t stream)
    {
        const auto view = storage.device();
        require(view.geometries.size == shapeCount && view.signedDistances.size == (shapeCount == 1 ? 8u : 20u) &&
                view.surfaceNodes.size == (shapeCount == 1 ? 3u : 7u) &&
                view.surfaceTriangles.size == (shapeCount == 1 ? 1u : 3u), "four device row counts");
        checkGeometryFieldsKernel<<<1, 2, 0, stream>>>(view, deviceResults);
        requireCuda(cudaGetLastError(), "launch geometry storage kernel");
        int results[2]{};
        requireCuda(cudaMemcpyAsync(results, deviceResults, shapeCount * sizeof(int), cudaMemcpyDeviceToHost, stream),
                    "read results");
        requireCuda(cudaStreamSynchronize(stream), "finish result transfer");
        for (std::size_t geometryIndex = 0; geometryIndex < shapeCount; ++geometryIndex)
        {
            require(results[geometryIndex] == 1, "GPU geometry fields and local connectivity");
        }
    }
}

int main()
{
    using namespace fundem;
    const test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    GeometryStorage storage;
    expectUploadRequired(storage);
    storage.upload(stream);
    require(storage.device().geometries.size == 0, "empty device view");

    int* deviceResults = nullptr;
    requireCuda(cudaMallocAsync(&deviceResults, 2 * sizeof(int), stream), "allocate results");
    addTestGeometry(storage, 0);
    expectUploadRequired(storage);
    storage.upload(stream);
    launchCheckUploadedShapes(storage, 1, deviceResults, stream);

    try
    {
        GeometryInput missingSamples;
        missingSamples.setGrid({}, {2, 2, 2}, 1);
        storage.add(missingSamples);
        require(false, "reject geometry with missing samples");
    }
    catch (const std::invalid_argument&)
    {
        launchCheckUploadedShapes(storage, 1, deviceResults, stream);
    }

    addTestGeometry(storage, 1);
    expectUploadRequired(storage);
    storage.upload(stream);
    launchCheckUploadedShapes(storage, 2, deviceResults, stream);
    requireCuda(cudaFreeAsync(deviceResults, stream), "release results");
}
