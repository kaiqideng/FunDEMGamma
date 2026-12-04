/// @file geometryCpu.cpp
#include "geometry/types/LevelSetGeometry.h"
#include "geometry/types/SignedDistance.h"
#include "geometry/types/SurfaceNode.h"
#include "geometry/types/SurfaceTriangle.h"

#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <type_traits>

namespace
{
    using namespace fundem;

    static_assert(std::is_trivially_copyable_v<SignedDistance>);
    static_assert(std::is_trivially_copyable_v<SurfaceNode>);
    static_assert(std::is_trivially_copyable_v<SurfaceTriangle>);
    static_assert(std::is_trivially_copyable_v<LevelSetGeometry>);

    void require(bool success, const char* description)
    {
        if (!success)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }
}

int main()
{
    using namespace fundem;
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    const Real infinity = std::numeric_limits<Real>::infinity();

    SignedDistance sample;
    require(sample.isValid() && sample.value() == 0, "zero is a valid surface distance");
    for (Real value : {1.5, -2.0, infinity, -infinity, nan})
    {
        sample.setValue(value);
        require((sample.value() == value || (std::isnan(value) && std::isnan(sample.value()))) && sample.isValid() == isFinite(value),
                "store signed distance and validate independently");
    }

    SurfaceNode node;
    require(!node.isValid() && node.localPosition() == Vec3::zero() && node.area() == 0, "unconfigured surface node");
    node.setLocalPosition({0, 3, 4});
    node.setArea(0.5);
    require(node.isValid(), "configured surface node");
    node.setLocalPosition({nan, 0, 0});
    require(std::isnan(node.localPosition().x) && !node.isValid(), "nonfinite local position");
    node.setLocalPosition({});
    for (Real area : {0.0, -1.0, infinity, nan})
    {
        node.setArea(area);
        require((node.area() == area || (std::isnan(area) && std::isnan(node.area()))) && !node.isValid(), "invalid surface area");
    }

    SurfaceTriangle triangle;
    require(!triangle.isValid() && triangle.nodeIndices()[0] == -1 && triangle.nodeIndices()[1] == -1 &&
            triangle.nodeIndices()[2] == -1, "unconfigured surface triangle");
    triangle.setNodeIndices({2, 0, 1});
    require(triangle.isValid() && triangle.nodeIndices()[0] == 2 && triangle.nodeIndices()[2] == 1,
            "three distinct local indices in winding order");
    const SurfaceTriangle::NodeIndices invalidTriangles[]{{-1, 0, 1}, {2, 2, 1}, {2, 0, 2}, {2, 0, 0}};
    for (const auto& indices : invalidTriangles)
    {
        triangle.setNodeIndices(indices);
        require(!triangle.isValid() && triangle.nodeIndices()[0] == indices[0] && triangle.nodeIndices()[1] == indices[1] &&
                triangle.nodeIndices()[2] == indices[2], "store invalid connectivity");
    }

    LevelSetGeometry geometry;
    require(!geometry.isValid() && geometry.gridSpacing() == 0 && geometry.inverseGridSpacing() == 0 && geometry.volume() == 0 &&
            geometry.unitDensityInertiaTensor() == Mat3::zero() && geometry.searchBoundingRadius() == 0, "unconfigured geometry");
    const Vec3 gridOrigin{2, -3, 1};
    geometry.setGrid(gridOrigin, {2, 4, 3}, 0.25);
    require(geometry.isValid() && geometry.gridSpacing() == 0.25 && geometry.inverseGridSpacing() == 4 && geometry.gridOrigin() == gridOrigin &&
            geometry.gridNodeCountsPerAxis()[0] == 2 && geometry.gridNodeCountsPerAxis()[1] == 4 &&
            geometry.gridNodeCountsPerAxis()[2] == 3 && geometry.boundingRadius() == 0, "configured fixed geometry");
    require(geometry.signedDistanceOffset() == 0 && geometry.surfaceNodeOffset() == 0 &&
            geometry.surfaceTriangleOffset() == 0, "array offsets start at zero");
    geometry.setSignedDistanceOffset(-1);
    require(geometry.signedDistanceOffset() == -1 && !geometry.isValid(), "negative sample offset");
    geometry.setSignedDistanceOffset(std::numeric_limits<int>::max());
    geometry.setSurfaceNodeOffset(-2);
    require(geometry.surfaceNodeOffset() == -2 && !geometry.isValid(), "negative node offset");
    geometry.setSurfaceNodeOffset(2);
    geometry.setSurfaceTriangleOffset(-3);
    require(geometry.surfaceTriangleOffset() == -3 && !geometry.isValid(), "negative triangle offset");
    geometry.setSurfaceTriangleOffset(7);
    require(geometry.isValid(), "restore nonnegative offsets");

    const Mat3 inertiaTensor{3, 1, 0, 1, 3, 0, 0, 0, 4};
    geometry.setVolume(3);
    require(geometry.volume() == 3 && geometry.unitDensityInertiaTensor() == Mat3::zero() && !geometry.isValid(),
            "setting volume preserves the tensor");
    geometry.setBoundingRadius(2);
    geometry.setUnitDensityInertiaTensor(inertiaTensor);
    require(geometry.isValid(), "configured movable geometry");
    const LevelSetGeometry savedGeometry = geometry;
    for (Real zeroSpacing : {0.0, -0.0})
    {
        std::feclearexcept(FE_DIVBYZERO | FE_INVALID);
        geometry.setGrid({}, {3, 3, 3}, zeroSpacing);
        require(std::fetestexcept(FE_DIVBYZERO | FE_INVALID) == 0 && !geometry.isValid() &&
                geometry.inverseGridSpacing() == std::copysign(infinity, zeroSpacing), "zero grid spacing stores its invalid reciprocal without division");
    }
    for (Real spacing : {-1.0, nan, infinity})
    {
        geometry.setGrid({}, {3, 3, 3}, spacing);
        require(!geometry.isValid(), "invalid grid spacing");
    }
    geometry.setGrid({nan, 0, 0}, {2, 3, 4}, 1);
    require(std::isnan(geometry.gridOrigin().x) && !geometry.isValid(), "nonfinite grid origin");
    geometry.setGrid({}, {2, 1, 4}, 1);
    require(geometry.gridNodeCountsPerAxis()[1] == 1 && !geometry.isValid(), "insufficient grid nodes");
    geometry = savedGeometry;
    for (Real radius : {-1.0, infinity, nan})
    {
        geometry.setBoundingRadius(radius);
        require((geometry.boundingRadius() == radius || (std::isnan(radius) && std::isnan(geometry.boundingRadius()))) && !geometry.isValid(),
                "invalid bounding radius");
    }
    geometry = savedGeometry;
    for (Real radius : {-1.0, infinity, nan})
    {
        geometry.setSearchBoundingRadius(radius);
        require(!geometry.isValid(), "invalid search bounding radius");
    }
    geometry = savedGeometry;
    const Mat3 invalidTensors[]{
        {3, 1, 0, 0, 3, 0, 0, 0, 4}, Mat3::diagonal({1, -1, 1}), Mat3::diagonal({1, 0, 1}), Mat3::diagonal({1, nan, 1})
    };
    for (const Mat3& tensor : invalidTensors)
    {
        geometry.setUnitDensityInertiaTensor(tensor);
        require(!geometry.isValid(), "invalid stored inertia tensor");
    }
    geometry = savedGeometry;
    for (Real volume : {-1.0, infinity, nan})
    {
        geometry.setVolume(volume);
        require((geometry.volume() == volume || (std::isnan(volume) && std::isnan(geometry.volume()))) && !geometry.isValid(), "invalid volume");
    }

    geometry = savedGeometry;
    geometry.setGrid({}, {2, 2, 2}, 0.125);
    require(geometry.gridSpacing() == 0.125 && geometry.inverseGridSpacing() == 8 && geometry.isValid() && geometry.volume() == 3 &&
            geometry.unitDensityInertiaTensor() == inertiaTensor, "grid replacement preserves volume and inertia");
    require(savedGeometry.gridSpacing() == 0.25 && savedGeometry.inverseGridSpacing() == 4, "metadata copy remains independent");
    geometry.setVolume(0);
    require(geometry.unitDensityInertiaTensor() == inertiaTensor && !geometry.isValid(), "reset volume independently");
    geometry.setUnitDensityInertiaTensor(Mat3::zero());
    require(geometry.volume() == 0 && geometry.isValid(), "reset both fields independently");
}
