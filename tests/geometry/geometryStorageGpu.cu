/// @file geometryStorageGpu.cu
#include "../CudaTestStream.h"
#include "geometry/storage/GeometryStorage.h"
#include "geometry/types/GeometryInput.h"
#include "geometry/types/LevelSetGeometry.h"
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
        const int sdfNodeCountX = 2 + geometryIndex;
        const Real marker = 10 * (1 + geometryIndex);
        geometry.setGrid({marker, 0, 0}, {sdfNodeCountX, 2, 2}, 0.5);
        geometry.setVolume(marker);
        geometry.setUnitDensityInertiaTensor(Mat3::identity() * marker);
        std::vector<Real> samples(sdfNodeCountX * 4);
        for (std::size_t sampleIndex = 0; sampleIndex < samples.size(); ++sampleIndex)
        {
            samples[sampleIndex] = marker - sampleIndex;
        }
        if (geometryIndex == 1)
        {
            // Only the second cell of this shape touches the surface at its upper corner.
            samples.back() = 0;
        }
        std::vector<SurfaceNode> surfaceNodes(3 + geometryIndex);
        for (std::size_t surfaceNodeIndex = 0; surfaceNodeIndex < surfaceNodes.size(); ++surfaceNodeIndex)
        {
            const Real coordinateScale = marker + surfaceNodeIndex;
            surfaceNodes[surfaceNodeIndex].setLocalPosition({3 * coordinateScale, 0, 4 * coordinateScale});
            surfaceNodes[surfaceNodeIndex].setArea(marker + surfaceNodeIndex);
        }
        std::vector<SurfaceTriangle> triangles(1 + geometryIndex);
        for (std::size_t triangleIndex = 0; triangleIndex < triangles.size(); ++triangleIndex)
        {
            triangles[triangleIndex].setNodeIndices({static_cast<int>(triangleIndex) + 2, 0, 1});
        }
        geometry.setSignedDistances(std::move(samples));
        geometry.setSurfaceNodes(std::move(surfaceNodes));
        geometry.setSurfaceTriangles(std::move(triangles));
        require(storage.add(geometry) == geometryIndex, "append shape in order");
    }

    __global__ void checkGeometryFieldsKernel(GeometryStorage::DeviceView view, int* results)
    {
        const int geometryIndex = static_cast<int>(threadIdx.x);
        if (static_cast<std::size_t>(geometryIndex) >= view.geometries_.size_)
        {
            return;
        }
        results[geometryIndex] = 0;
        const auto& sdfGridNodeCountsPerAxis =
            view.geometries_.get<LevelSetGeometry::GridNodeCountsPerAxisField>(geometryIndex);
        const int signedDistanceOffset =
            view.geometries_.get<LevelSetGeometry::SignedDistanceOffsetField>(geometryIndex);
        const int surfaceNodeOffset = view.geometries_.get<LevelSetGeometry::SurfaceNodeOffsetField>(geometryIndex);
        const int surfaceTriangleOffset =
            view.geometries_.get<LevelSetGeometry::SurfaceTriangleOffsetField>(geometryIndex);
        if (sdfGridNodeCountsPerAxis[0] != 2 + geometryIndex || sdfGridNodeCountsPerAxis[1] != 2 ||
            sdfGridNodeCountsPerAxis[2] != 2 || signedDistanceOffset != 8 * geometryIndex ||
            surfaceNodeOffset != 3 * geometryIndex || surfaceTriangleOffset != geometryIndex)
        {
            return;
        }
        const int finalSample =
            sdfGridNodeCountsPerAxis[0] * sdfGridNodeCountsPerAxis[1] * sdfGridNodeCountsPerAxis[2] - 1;
        const auto& vertices =
            view.surfaceTriangles_.get<SurfaceTriangle::NodeIndicesField>(surfaceTriangleOffset + geometryIndex);
        static_assert(std::is_same_v<decltype(view.surfaceTriangles_.get<SurfaceTriangle::NodeIndicesField>(0)),
                                     const SurfaceTriangle::NodeIndices&>);
        static_assert(std::is_same_v<decltype(view.signedDistances_.data_[0]), const Real&>);
        if (vertices[0] != geometryIndex + 2 || vertices[1] != 0 || vertices[2] != 1)
        {
            return;
        }
        const Real marker = 10 * (1 + geometryIndex);
        const int firstSurfaceNodeRow = surfaceNodeOffset + vertices[0];
        const Real vertexScale = marker + vertices[0];
        const Real surfaceRadius = 5 * (marker + 2 + geometryIndex);
        const Real searchRadius = view.geometries_.get<LevelSetGeometry::SearchBoundingRadiusField>(geometryIndex);
        results[geometryIndex] =
            view.geometries_.get<LevelSetGeometry::GridOriginField>(geometryIndex) == Vec3{marker, 0, 0} &&
            view.geometries_.get<LevelSetGeometry::GridSpacingField>(geometryIndex) == 0.5 &&
            view.geometries_.get<LevelSetGeometry::InverseGridSpacingField>(geometryIndex) == 2 &&
            view.geometries_.get<LevelSetGeometry::BoundingRadiusField>(geometryIndex) == surfaceRadius &&
            searchRadius > surfaceRadius && isNearlyEqual(searchRadius, surfaceRadius) &&
            view.geometries_.get<LevelSetGeometry::VolumeField>(geometryIndex) == marker &&
            view.geometries_.get<LevelSetGeometry::UnitDensityInertiaTensorField>(geometryIndex) ==
                Mat3::identity() * marker &&
            view.signedDistances_.data_[signedDistanceOffset] == marker &&
            view.signedDistances_.data_[signedDistanceOffset + finalSample] ==
                (geometryIndex == 1 ? 0 : marker - finalSample) &&
            view.sdfCellContactFlags_[signedDistanceOffset] == 0 &&
            view.sdfCellContactFlags_[signedDistanceOffset + 1] == geometryIndex &&
            view.sdfCellContactFlags_[signedDistanceOffset + finalSample] == 0 &&
            view.surfaceNodes_.get<SurfaceNode::LocalPositionField>(firstSurfaceNodeRow) ==
                Vec3{3 * vertexScale, 0, 4 * vertexScale} &&
            view.surfaceNodes_.get<SurfaceNode::AreaField>(firstSurfaceNodeRow) == marker + vertices[0];
    }

    void launchCheckUploadedShapes(
        const GeometryStorage& storage,
        std::size_t shapeCount,
        int* deviceResults,
        cudaStream_t stream)
    {
        const auto view = storage.device();
        require(view.geometries_.size_ == shapeCount && view.signedDistances_.size_ == (shapeCount == 1 ? 8u : 20u) &&
                view.surfaceNodes_.size_ == (shapeCount == 1 ? 3u : 7u) &&
                view.surfaceTriangles_.size_ == (shapeCount == 1 ? 1u : 3u), "four device row counts");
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
    require(storage.device().geometries_.size_ == 0, "empty device view");

    int* deviceResults = nullptr;
    requireCuda(cudaMallocAsync(&deviceResults, 2 * sizeof(int), stream), "allocate results");
    addTestGeometry(storage, 0);
    expectUploadRequired(storage);
    storage.uploadForContactSearch(stream);
    const auto search = storage.contactSearchDevice();
    require(search.geometries_.size_ == 1 && search.signedDistances_.size_ == 8 &&
            search.surfaceNodes_.size_ == 3 && search.sdfCellContactFlags_ != nullptr &&
            search.surfaceTriangles_.size_ == 0 && storage.device().surfaceTriangles_.size_ == 0,
            "search upload leaves connectivity on the host");
    require(storage.surfaceTriangle(0, 0).nodeIndices()[0] == 2, "host triangle remains available for output");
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
    storage.uploadForContactSearch(stream);
    require(storage.device().surfaceTriangles_.size_ == 0 && storage.contactSearchDevice().geometries_.size_ == 2,
            "search upload after an append never returns stale connectivity");
    storage.upload(stream);
    launchCheckUploadedShapes(storage, 2, deviceResults, stream);
    requireCuda(cudaFreeAsync(deviceResults, stream), "release results");
}
