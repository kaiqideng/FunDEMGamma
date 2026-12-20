/// @file geometryStorageCpu.cpp
#include "geometry/storage/GeometryStorage.h"
#include "geometry/types/GeometryInput.h"
#include "geometry/types/SurfaceNode.h"
#include "geometry/types/SurfaceTriangle.h"
#include "math/Constants.h"
#include "math/Mat3.h"
#include "math/Vec3.h"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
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

    void checkSearchBoundingRadius()
    {
        GeometryStorage storage;
        GeometryInput shape;
        shape.setGrid({3, 0, 0}, {2, 2, 2}, 1);
        std::vector<Real> samples(8);
        for (int sampleIndex = 0; sampleIndex < 8; ++sampleIndex)
        {
            const Vec3 position{3.0 + sampleIndex % 2, static_cast<Real>((sampleIndex / 2) % 2), static_cast<Real>(sampleIndex / 4)};
            samples[sampleIndex] = norm(position) - 1.0;
        }
        // This crop of a unit-sphere SDF is wholly positive. A large sphere can still make contact in it.
        shape.setSignedDistances(samples);
        const int positiveIndex = storage.add(shape);
        const Real positiveRadius = storage.geometry(positiveIndex).searchBoundingRadius();
        require(positiveRadius >= 1 && isNearlyEqual(positiveRadius, 1) &&
                storage.geometry(positiveIndex).boundingRadius() == 0, "all-positive field and empty surface");

        const Real farthestCorner = norm(Vec3{4, 1, 1});
        for (auto& sample : samples)
        {
            sample = -10;
        }
        shape.setSignedDistances(samples);
        const int negativeIndex = storage.add(shape);
        const Real negativeRadius = storage.geometry(negativeIndex).searchBoundingRadius();
        require(negativeRadius >= farthestCorner && isNearlyEqual(negativeRadius, farthestCorner),
                "all-negative field bounded by its outer grid corner");

        for (auto& sample : samples)
        {
            sample = 10;
        }
        shape.setSignedDistances(samples);
        const int emptyIndex = storage.add(shape);
        require(storage.geometry(emptyIndex).searchBoundingRadius() == 0, "distant positive field with zero lower bound");
        samples.back() = 0;
        shape.setSignedDistances(samples);
        const int zeroIndex = storage.add(shape);
        const Real zeroRadius = storage.geometry(zeroIndex).searchBoundingRadius();
        require(zeroRadius * zeroRadius >= 18 && isNearlyEqual(zeroRadius, farthestCorner),
                "isolated zero on outer sample retains its rounded corner distance");

        // Index 3 lies at -2^-55 m for these binary64 inputs. A separately rounded product puts it at zero.
        shape.setGrid({-0.30000000000000004, 0, 0}, {5, 2, 2}, 0.1);
        samples.resize(20);
        for (auto& sample : samples)
        {
            sample = 1;
        }
        samples[3] = 0;
        shape.setSignedDistances(samples);
        const int translatedIndex = storage.add(shape);
        require(storage.geometry(translatedIndex).searchBoundingRadius() >= 0x1p-55,
                "search radius encloses a surface sample after coordinate cancellation");
    }

    template <class t_exception, class t_operation>
    void requireException(const t_operation& operation, const char* description)
    {
        try
        {
            operation();
        }
        catch (const t_exception&)
        {
            return;
        }
        require(false, description);
    }
}

int main()
{
    using namespace fundem;

    checkSearchBoundingRadius();

    GeometryStorage storage;
    require(storage.size() == 0, "empty geometry storage");
    requireException<std::out_of_range>([&]
        {
            storage.geometry(0);
        }, "reject missing geometry");

    GeometryInput shape;
    shape.setGrid({10, 0, 0}, {2, 2, 2}, 0.5);
    shape.setVolume(2);
    shape.setUnitDensityInertiaTensor(Mat3::diagonal({4, 5, 6}));
    std::vector<Real> samples(8);
    samples.back() = -4;
    std::vector<SurfaceNode> nodes(3);
    for (auto& node : nodes)
    {
        node.setArea(1);
    }
    nodes.front().setLocalPosition({0, -3, 4});
    nodes.back().setLocalPosition({2, 0, 0});
    SurfaceTriangle triangle;
    triangle.setNodeIndices({2, 0, 1});
    shape.setSignedDistances(samples);
    shape.setSurfaceNodes(nodes);
    shape.setSurfaceTriangles({triangle});

    require(storage.add(shape) == 0, "first geometry index");
    const auto& firstShape = storage.geometry(0);
    require(firstShape.signedDistanceOffset() == 0 && firstShape.surfaceNodeOffset() == 0 &&
            firstShape.surfaceTriangleOffset() == 0 && firstShape.gridOrigin() == Vec3{10, 0, 0} &&
            firstShape.gridSpacing() == shape.gridSpacing() && firstShape.inverseGridSpacing() == 2 && firstShape.boundingRadius() == 5 &&
            firstShape.volume() == 2 && firstShape.unitDensityInertiaTensor() == Mat3::diagonal({4, 5, 6}),
            "convert physical spacing and derive the largest local node distance");

    GeometryInput sdfGridOnlyShape;
    sdfGridOnlyShape.setGrid({}, {2, 3, 2}, 1);
    sdfGridOnlyShape.setSignedDistances(std::vector<Real>(12));
    require(storage.add(sdfGridOnlyShape) == 1 && storage.geometry(1).boundingRadius() == 0, "empty surface radius");
    require(storage.signedDistanceData(1)[0] == 0 && storage.signedDistance(1, 11) == 0,
            "default signed distances remain zero");
    const unsigned char* sdfCellFlags = storage.sdfCellContactFlagData(1);
    require(sdfCellFlags[0] == 1 && sdfCellFlags[2] == 1 && sdfCellFlags[1] == 0 && sdfCellFlags[11] == 0,
            "surface cells are flagged and unused upper faces default to zero");
    samples.back() = -8;
    nodes.back().setArea(3);
    nodes.back().setLocalPosition({0, 6, 8});
    shape.setSignedDistances(samples);
    shape.setSurfaceNodes(nodes);
    require(storage.add(shape) == 2 && storage.geometry(2).boundingRadius() == 10 &&
            storage.geometry(0).boundingRadius() == 5, "reuse input and recompute the new geometry radius");

    require(storage.geometry(1).signedDistanceOffset() == 8 && storage.geometry(1).surfaceNodeOffset() == 3 &&
            storage.geometry(1).surfaceTriangleOffset() == 1 && storage.geometry(2).signedDistanceOffset() == 20 &&
            storage.geometry(2).surfaceNodeOffset() == 3 && storage.geometry(2).surfaceTriangleOffset() == 1,
            "three independent offsets across an empty mesh");
    require(storage.signedDistanceCount(0) == 8 && storage.surfaceNodeCount(0) == 3 &&
            storage.surfaceTriangleCount(0) == 1 && storage.signedDistanceCount(1) == 12 &&
            storage.surfaceNodeCount(1) == 0 && storage.surfaceTriangleCount(1) == 0 &&
            storage.signedDistanceCount(2) == 8 && storage.surfaceNodeCount(2) == 3 &&
            storage.surfaceTriangleCount(2) == 1, "middle and final geometry ranges");
    const auto& localTriangleNodes = storage.surfaceTriangle(2, 0).nodeIndices();
    require(storage.signedDistance(0, 7) == -4 && storage.signedDistance(2, 7) == -8 &&
            localTriangleNodes[0] == 2 && localTriangleNodes[1] == 0 && localTriangleNodes[2] == 1 &&
            storage.surfaceNode(2, localTriangleNodes[0]).area() == 3 && storage.surfaceNode(0, 2).area() == 1,
            "local data and triangle connectivity for two geometries");
    requireException<std::out_of_range>([&]
        {
            storage.signedDistance(0, 8);
        }, "sample in the next geometry");
    requireException<std::out_of_range>([&]
        {
            storage.surfaceNode(1, 0);
        }, "node in the next geometry");
    requireException<std::out_of_range>([&]
        {
            storage.surfaceTriangle(1, 0);
        }, "triangle in the next geometry");
    requireException<std::out_of_range>([&]
        {
            storage.signedDistance(3, 0);
        }, "invalid owning geometry");

    GeometryInput invalidShape = shape;
    const auto rejectInvalidShape = [&](const char* description)
    {
        requireException<std::invalid_argument>([&]
            {
                storage.add(invalidShape);
            }, description);
    };
    const Real invalidSdfGridSpacings[]{0, -1, std::numeric_limits<Real>::infinity(),
                                 std::numeric_limits<Real>::quiet_NaN()};
    for (const Real sdfGridSpacing : invalidSdfGridSpacings)
    {
        invalidShape.setGrid({}, {2, 2, 2}, sdfGridSpacing);
        rejectInvalidShape("invalid grid spacing");
    }
    invalidShape.setGrid({}, {2, 0, 2}, 1);
    rejectInvalidShape("invalid grid count");
    invalidShape = shape;
    invalidShape.setVolume(-1);
    rejectInvalidShape("negative volume");
    invalidShape.setVolume(0);
    rejectInvalidShape("mismatched inertia and volume");
    invalidShape = shape;
    invalidShape.setUnitDensityInertiaTensor(Mat3::diagonal({-1, 1, 1}));
    rejectInvalidShape("indefinite inertia");
    invalidShape = shape;
    invalidShape.setSignedDistances({});
    rejectInvalidShape("wrong grid size");
    const Real invalidSignedDistances[]{std::numeric_limits<Real>::quiet_NaN(),
                                        std::numeric_limits<Real>::infinity(),
                                        -std::numeric_limits<Real>::infinity()};
    for (const Real invalidDistance : invalidSignedDistances)
    {
        samples[2] = invalidDistance;
        invalidShape.setSignedDistances(samples);
        rejectInvalidShape("nonfinite signed distance");
    }
    invalidShape = shape;
    invalidShape.setSurfaceNodes({SurfaceNode{}});
    rejectInvalidShape("invalid node");
    invalidShape = shape;
    invalidShape.setSurfaceTriangles({SurfaceTriangle{}});
    rejectInvalidShape("invalid triangle");
    triangle.setNodeIndices({0, 2, 3});
    invalidShape.setSurfaceTriangles({triangle});
    rejectInvalidShape("triangle references another geometry's nodes");
    GeometryInput oversizedShape;
    const int maxIndex = std::numeric_limits<int>::max();
    oversizedShape.setGrid({}, {maxIndex, maxIndex, maxIndex}, 1);
    requireException<std::length_error>([&]
        {
            storage.add(oversizedShape);
        },
                                        "grid product exceeds the supported index range");
    require(storage.size() == 3 && storage.signedDistanceCount(2) == 8 && storage.surfaceNodeCount(2) == 3 &&
            storage.surfaceTriangleCount(2) == 1 && storage.signedDistance(2, 7) == -8,
            "rejected geometries preserve existing rows and payloads");
}
