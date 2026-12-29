/// @file myLevelsetGeometry.cpp
#include "myLevelsetGeometry.h"
#include "math/FixedArray.h"

#include "geometry/types/SurfaceNode.h"
#include "math/Mat3.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <exception>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <unordered_map>
#include <utility>

namespace fundem
{
    myLevelsetGeometry::~myLevelsetGeometry() = default;

    const Vec3& myLevelsetGeometry::centroidOffset() const noexcept
    {
        return centroidOffset_;
    }

    void myLevelsetGeometry::buildLevelsetGrid(int intervalCountOnLongestAxis)
    {
        buildLevelsetGrid(intervalCountOnLongestAxis, isFixedByDefault());
    }

    void myLevelsetGeometry::buildLevelsetGrid(int intervalCountOnLongestAxis, bool isFixed)
    {
        if (intervalCountOnLongestAxis <= 0)
        {
            throw std::invalid_argument("Level-set resolution must be positive.");
        }
        Vec3 minimumSamplingPosition, maximumSamplingPosition;
        samplingBounds(minimumSamplingPosition, maximumSamplingPosition);
        const Vec3 extent = maximumSamplingPosition - minimumSamplingPosition;
        const Real longestSamplingExtent = std::max({extent.x, extent.y, extent.z});
        // The resolution is positive, as checked above.
        buildSampledGeometry(
            minimumSamplingPosition, maximumSamplingPosition, longestSamplingExtent / intervalCountOnLongestAxis, 2,
            isFixed);
    }

    void myLevelsetGeometry::buildLevelsetGrid(Real sdfGridSpacing, int paddingNodeCountPerSide)
    {
        buildLevelsetGrid(sdfGridSpacing, paddingNodeCountPerSide, isFixedByDefault());
    }

    void myLevelsetGeometry::buildLevelsetGrid(Real sdfGridSpacing, int paddingNodeCountPerSide, bool isFixed)
    {
        Vec3 minimumSamplingPosition, maximumSamplingPosition;
        samplingBounds(minimumSamplingPosition, maximumSamplingPosition);
        buildSampledGeometry(
            minimumSamplingPosition, maximumSamplingPosition, sdfGridSpacing, paddingNodeCountPerSide, isFixed);
    }

    bool myLevelsetGeometry::isFixedByDefault() const noexcept
    {
        return false;
    }

    void myLevelsetGeometry::clearBuiltGeometry() noexcept
    {
        GeometryInput::operator=(GeometryInput{});
        centroidOffset_ = {};
    }

    void myLevelsetGeometry::buildSampledGeometry(
        const Vec3& minimumSamplingPosition,
        const Vec3& maximumSamplingPosition,
        Real sdfGridSpacing,
        int paddingNodeCountPerSide,
        bool isFixed)
    {
        if (!isFinite(minimumSamplingPosition) || !isFinite(maximumSamplingPosition) ||
            maximumSamplingPosition.x <= minimumSamplingPosition.x ||
            maximumSamplingPosition.y <= minimumSamplingPosition.y ||
            maximumSamplingPosition.z <= minimumSamplingPosition.z)
        {
            throw std::invalid_argument("Level-set sampling bounds must be finite with positive extent.");
        }
        if (!isFinite(sdfGridSpacing) || sdfGridSpacing <= 0 || paddingNodeCountPerSide < 0)
        {
            throw std::invalid_argument("Expected positive finite level-set spacing and nonnegative padding.");
        }
        // The spacing is positive. GeometryStorage requires its reciprocal for interpolation.
        const Real inverseSdfGridSpacing = 1 / sdfGridSpacing;
        if (!isFinite(inverseSdfGridSpacing))
        {
            throw std::invalid_argument("Level-set spacing does not have a finite reciprocal.");
        }

        GeometryInput input;
        const std::size_t sdfGridNodeCount = configureSdfGrid(
            input, minimumSamplingPosition, maximumSamplingPosition, sdfGridSpacing, paddingNodeCountPerSide);
        std::vector<Real> signedDistances(sdfGridNodeCount);
        launchSampleSignedDistances(signedDistances, input);
        input.setSignedDistances(std::move(signedDistances));

        Vec3 centroidInSourceFrame;
        if (!isFixed)
        {
            integrateMassProperties(centroidInSourceFrame, input, inverseSdfGridSpacing);
        }
        std::vector<Vec3> surfaceNodePositions;
        std::vector<SurfaceTriangle> surfaceTriangles;
        sampleSurface(surfaceNodePositions, surfaceTriangles, sdfGridSpacing);
        input.setSurfaceNodes(buildSurfaceNodes(surfaceNodePositions, surfaceTriangles, centroidInSourceFrame));
        input.setSurfaceTriangles(std::move(surfaceTriangles));

        static_cast<GeometryInput&>(*this) = std::move(input);
        centroidOffset_ = centroidInSourceFrame;
    }

    void myLevelsetGeometry::launchSampleSignedDistances(
        std::vector<Real>& signedDistances,
        const GeometryInput& sdfGrid) const
    {
        const auto& sdfGridNodeCountsPerAxis = sdfGrid.gridNodeCountsPerAxis();
        const Vec3& sdfGridOriginInSourceFrame = sdfGrid.gridOrigin();
        const Real sdfGridSpacing = sdfGrid.gridSpacing();
        const std::size_t sdfGridNodesPerPlane =
            static_cast<std::size_t>(sdfGridNodeCountsPerAxis[0]) * sdfGridNodeCountsPerAxis[1];
        const int sdfGridPlaneCount = sdfGridNodeCountsPerAxis[2];
        const auto sampleSdfGridPlane = [&](int z)
        {
            std::size_t sdfGridNodeIndex = static_cast<std::size_t>(z) * sdfGridNodesPerPlane;
            for (int y = 0; y < sdfGridNodeCountsPerAxis[1]; ++y)
            {
                for (int x = 0; x < sdfGridNodeCountsPerAxis[0]; ++x)
                {
                    const Vec3 sdfGridNodePosition =
                        sdfGridOriginInSourceFrame + Vec3{x * sdfGridSpacing, y * sdfGridSpacing, z * sdfGridSpacing};
                    const Real signedDistance = evaluateSignedDistance(sdfGridNodePosition);
                    if (!isFinite(signedDistance))
                    {
                        throw std::domain_error("Level-set sampling produced a non-finite distance.");
                    }
                    signedDistances[sdfGridNodeIndex++] = signedDistance;
                }
            }
        };

#ifdef _OPENMP
        constexpr std::size_t k_minimumParallelSdfGridNodeCount = 4096;
        if (signedDistances.size() >= k_minimumParallelSdfGridNodeCount && omp_get_max_threads() > 1)
        {
            std::exception_ptr firstSamplingError;
            int firstFailedSdfGridPlaneIndex = sdfGridPlaneCount;
#pragma omp parallel for schedule(static)
            for (int z = 0; z < sdfGridPlaneCount; ++z)
            {
                try
                {
                    sampleSdfGridPlane(z);
                }
                catch (...)
                {
                    // Keep the earliest error in grid order and rethrow it on the caller's thread.
#pragma omp critical(fundem_level_set_sampling_error)
                    {
                        if (z < firstFailedSdfGridPlaneIndex)
                        {
                            firstFailedSdfGridPlaneIndex = z;
                            firstSamplingError = std::current_exception();
                        }
                    }
                }
            }
            if (firstSamplingError)
            {
                std::rethrow_exception(firstSamplingError);
            }
            return;
        }
#endif
        for (int z = 0; z < sdfGridPlaneCount; ++z)
        {
            sampleSdfGridPlane(z);
        }
    }

    std::size_t myLevelsetGeometry::configureSdfGrid(
        GeometryInput& input,
        const Vec3& minimumSamplingPosition,
        const Vec3& maximumSamplingPosition,
        Real sdfGridSpacing,
        int paddingNodeCountPerSide)
    {
        constexpr int k_maxHalfAxisIntervalCount = (std::numeric_limits<int>::max() - 1) / 2;
        constexpr std::size_t k_maxSdfGridNodeCount = std::numeric_limits<int>::max();
        const Vec3 halfExtent = (maximumSamplingPosition - minimumSamplingPosition) * 0.5;
        const Vec3 center = minimumSamplingPosition + halfExtent;
        const Real paddingLength = paddingNodeCountPerSide * sdfGridSpacing;
        Vec3 sdfGridOriginInSourceFrame;
        FixedArray<int, 3> sdfGridNodeCountsPerAxis{};
        std::size_t sdfGridNodeCount = 1;
        for (std::size_t axis = 0; axis < sdfGridNodeCountsPerAxis.size(); ++axis)
        {
            // The caller has verified that the SDF grid spacing is positive.
            const Real halfAxisIntervalCount = std::ceil((halfExtent[axis] + paddingLength) / sdfGridSpacing);
            if (!(halfAxisIntervalCount >= 1 && halfAxisIntervalCount <= k_maxHalfAxisIntervalCount))
            {
                throw std::length_error("Level-set grid axis exceeds the int index range.");
            }
            sdfGridNodeCountsPerAxis[axis] = 2 * static_cast<int>(halfAxisIntervalCount) + 1;
            // Each axis has at least three nodes.
            if (sdfGridNodeCount > k_maxSdfGridNodeCount / static_cast<std::size_t>(sdfGridNodeCountsPerAxis[axis]))
            {
                throw std::length_error("Level-set grid size exceeds the int index range.");
            }
            sdfGridNodeCount *= static_cast<std::size_t>(sdfGridNodeCountsPerAxis[axis]);
            sdfGridOriginInSourceFrame[axis] = center[axis] - sdfGridSpacing * halfAxisIntervalCount;
        }
        input.setGrid(sdfGridOriginInSourceFrame, sdfGridNodeCountsPerAxis, sdfGridSpacing);
        return sdfGridNodeCount;
    }

    Real myLevelsetGeometry::computeSmoothedSolidFraction(Real distanceInSdfGridSpacings) noexcept
    {
        constexpr Real k_smoothingHalfWidth = 1.5;
        if (distanceInSdfGridSpacings <= -k_smoothingHalfWidth)
        {
            return 1;
        }
        if (distanceInSdfGridSpacings >= k_smoothingHalfWidth)
        {
            return 0;
        }
        const Real scaledDistance = -distanceInSdfGridSpacings / k_smoothingHalfWidth;
        return 0.5 * (1 + scaledDistance + std::sin(k_pi * scaledDistance) / k_pi);
    }

    void myLevelsetGeometry::integrateMassProperties(
        Vec3& centroidInSourceFrame, GeometryInput& input, Real inverseSdfGridSpacing)
    {
        const auto& sdfGridNodeCountsPerAxis = input.gridNodeCountsPerAxis();
        const auto& signedDistances = input.signedDistances();
        const Real sdfGridSpacing = input.gridSpacing();
        const Real sdfNodeVolume = sdfGridSpacing * sdfGridSpacing * sdfGridSpacing;

        Real solidFractionSum = 0;
        Vec3 solidFractionWeightedPositionSum;
        std::size_t sdfGridNodeIndex = 0;
        for (int z = 0; z < sdfGridNodeCountsPerAxis[2]; ++z)
        {
            for (int y = 0; y < sdfGridNodeCountsPerAxis[1]; ++y)
            {
                for (int x = 0; x < sdfGridNodeCountsPerAxis[0]; ++x)
                {
                    const Real solidFraction = computeSmoothedSolidFraction(
                        signedDistances[sdfGridNodeIndex++] * inverseSdfGridSpacing);
                    const Vec3 positionFromSdfGridOrigin{x * sdfGridSpacing, y * sdfGridSpacing, z * sdfGridSpacing};
                    solidFractionSum += solidFraction;
                    solidFractionWeightedPositionSum += solidFraction * positionFromSdfGridOrigin;
                }
            }
        }
        const Real volume = solidFractionSum * sdfNodeVolume;
        if (!isFinite(volume) || volume <= 0)
        {
            throw std::domain_error("Moving level-set geometry must have positive sampled volume.");
        }
        // Positive volume requires a positive solid fraction sum and node volume.
        const Vec3 centroidFromSdfGridOrigin = solidFractionWeightedPositionSum / solidFractionSum;
        centroidInSourceFrame = input.gridOrigin() + centroidFromSdfGridOrigin;

        Mat3 unitDensityInertiaTensor;
        sdfGridNodeIndex = 0;
        for (int z = 0; z < sdfGridNodeCountsPerAxis[2]; ++z)
        {
            for (int y = 0; y < sdfGridNodeCountsPerAxis[1]; ++y)
            {
                for (int x = 0; x < sdfGridNodeCountsPerAxis[0]; ++x)
                {
                    const Real signedDistance = signedDistances[sdfGridNodeIndex++];
                    const Real sdfNodeMassAtUnitDensity =
                        sdfNodeVolume * computeSmoothedSolidFraction(signedDistance * inverseSdfGridSpacing);
                    const Vec3 positionFromCentroid =
                        Vec3{x * sdfGridSpacing, y * sdfGridSpacing, z * sdfGridSpacing} - centroidFromSdfGridOrigin;
                    unitDensityInertiaTensor(0, 0) +=
                        sdfNodeMassAtUnitDensity * (positionFromCentroid.y * positionFromCentroid.y +
                                                 positionFromCentroid.z * positionFromCentroid.z);
                    unitDensityInertiaTensor(1, 1) +=
                        sdfNodeMassAtUnitDensity * (positionFromCentroid.x * positionFromCentroid.x +
                                                 positionFromCentroid.z * positionFromCentroid.z);
                    unitDensityInertiaTensor(2, 2) +=
                        sdfNodeMassAtUnitDensity * (positionFromCentroid.x * positionFromCentroid.x +
                                                 positionFromCentroid.y * positionFromCentroid.y);
                    unitDensityInertiaTensor(0, 1) -=
                        sdfNodeMassAtUnitDensity * positionFromCentroid.x * positionFromCentroid.y;
                    unitDensityInertiaTensor(0, 2) -=
                        sdfNodeMassAtUnitDensity * positionFromCentroid.x * positionFromCentroid.z;
                    unitDensityInertiaTensor(1, 2) -=
                        sdfNodeMassAtUnitDensity * positionFromCentroid.y * positionFromCentroid.z;
                }
            }
        }
        unitDensityInertiaTensor(1, 0) = unitDensityInertiaTensor(0, 1);
        unitDensityInertiaTensor(2, 0) = unitDensityInertiaTensor(0, 2);
        unitDensityInertiaTensor(2, 1) = unitDensityInertiaTensor(1, 2);
        if (!isSymmetricPositiveDefinite(unitDensityInertiaTensor))
        {
            throw std::domain_error(
                "Moving level-set geometry requires a positive definite unitDensityInertiaTensor tensor.");
        }
        input.setGrid(-centroidFromSdfGridOrigin, sdfGridNodeCountsPerAxis, sdfGridSpacing);
        input.setVolume(volume);
        input.setUnitDensityInertiaTensor(unitDensityInertiaTensor);
    }

    std::vector<SurfaceNode> myLevelsetGeometry::buildSurfaceNodes(
        const std::vector<Vec3>& surfaceNodePositions,
        const std::vector<SurfaceTriangle>& surfaceTriangles,
        const Vec3& centroidInSourceFrame)
    {
        std::vector<SurfaceNode> surfaceNodes(surfaceNodePositions.size());
        for (std::size_t surfaceNodeIndex = 0; surfaceNodeIndex < surfaceNodes.size(); ++surfaceNodeIndex)
        {
            surfaceNodes[surfaceNodeIndex].setLocalPosition(surfaceNodePositions[surfaceNodeIndex] -
                                                            centroidInSourceFrame);
        }

        if (surfaceTriangles.empty() && !surfaceNodes.empty())
        {
            Real surfaceNodeBoundingRadius = 0;
            for (const auto& surfaceNode : surfaceNodes)
            {
                surfaceNodeBoundingRadius = std::max(surfaceNodeBoundingRadius, norm(surfaceNode.localPosition()));
            }
            // This fallback runs only when there is at least one node.
            const Real surfaceNodeArea = 4 * k_pi * surfaceNodeBoundingRadius * surfaceNodeBoundingRadius /
                                         static_cast<Real>(surfaceNodes.size());
            for (auto& surfaceNode : surfaceNodes)
            {
                surfaceNode.setArea(surfaceNodeArea);
            }
        }
        for (const auto& triangle : surfaceTriangles)
        {
            const auto& surfaceNodeIndices = triangle.nodeIndices();
            if (!triangle.isValid())
            {
                throw std::invalid_argument("Level-set surface triangle has invalid node indices.");
            }
            for (const int surfaceNodeIndex : surfaceNodeIndices)
            {
                if (static_cast<std::size_t>(surfaceNodeIndex) >= surfaceNodes.size())
                {
                    throw std::invalid_argument("Level-set triangle references an out-of-range node.");
                }
            }
            const Vec3& first = surfaceNodePositions[surfaceNodeIndices[0]];
            const Vec3& second = surfaceNodePositions[surfaceNodeIndices[1]];
            const Vec3& third = surfaceNodePositions[surfaceNodeIndices[2]];
            // The cross product gives twice the area. Each of the three nodes receives one third.
            const Real surfaceNodeArea = norm(cross(second - first, third - first)) / 6;
            if (!isFinite(surfaceNodeArea) || surfaceNodeArea <= 0)
            {
                throw std::invalid_argument("Level-set surface triangle must have finite positive area.");
            }
            for (const int surfaceNodeIndex : surfaceNodeIndices)
            {
                surfaceNodes[surfaceNodeIndex].setArea(surfaceNodes[surfaceNodeIndex].area() + surfaceNodeArea);
            }
        }
        for (const auto& surfaceNode : surfaceNodes)
        {
            if (!surfaceNode.isValid())
            {
                throw std::invalid_argument("Level-set surface nodes require finite positions and positive areas.");
            }
        }
        return surfaceNodes;
    }
} // namespace fundem

namespace fundem::levelset
{
    namespace
    {
        /// Appends an oriented triangle using three local surface node indices.
        void appendTriangle(std::vector<SurfaceTriangle>& triangles, int first, int second, int third)
        {
            SurfaceTriangle triangle;
            triangle.setNodeIndices({first, second, third});
            triangles.push_back(triangle);
        }

        /// Encodes an unordered edge of two nonnegative, int-sized node indices.
        std::uint64_t surfaceEdgeKey(int first, int second) noexcept
        {
            const auto low = static_cast<std::uint64_t>(std::min(first, second));
            const auto high = static_cast<std::uint64_t>(std::max(first, second));
            return (low << 32U) | high;
        }

        /// Returns the squared distance to a nondegenerate triangle, including its edges and vertices.
        Real pointTriangleDistanceSquared(
            const Vec3& point, const Vec3& first, const Vec3& second, const Vec3& third) noexcept
        {
            const Vec3 firstEdge = second - first;
            const Vec3 secondEdge = third - first;
            const Vec3 fromFirst = point - first;
            const Real firstProjection = dot(firstEdge, fromFirst);
            const Real secondProjection = dot(secondEdge, fromFirst);
            if (firstProjection <= 0 && secondProjection <= 0)
            {
                return normSquared(fromFirst);
            }
            const Vec3 fromSecond = point - second;
            const Real projectionFromSecond = dot(firstEdge, fromSecond);
            const Real otherProjectionFromSecond = dot(secondEdge, fromSecond);
            if (projectionFromSecond >= 0 && otherProjectionFromSecond <= projectionFromSecond)
            {
                return normSquared(fromSecond);
            }
            const Real firstEdgeRegion =
                firstProjection * otherProjectionFromSecond - projectionFromSecond * secondProjection;
            if (firstEdgeRegion <= 0 && firstProjection >= 0 && projectionFromSecond <= 0)
            {
                // The projection lies between distinct endpoints, so their projection difference is positive.
                const Real fraction = firstProjection / (firstProjection - projectionFromSecond);
                return normSquared(fromFirst - firstEdge * fraction);
            }
            const Vec3 fromThird = point - third;
            const Real projectionFromThird = dot(firstEdge, fromThird);
            const Real otherProjectionFromThird = dot(secondEdge, fromThird);
            if (otherProjectionFromThird >= 0 && projectionFromThird <= otherProjectionFromThird)
            {
                return normSquared(fromThird);
            }
            const Real secondEdgeRegion =
                projectionFromThird * secondProjection - firstProjection * otherProjectionFromThird;
            if (secondEdgeRegion <= 0 && secondProjection >= 0 && otherProjectionFromThird <= 0)
            {
                // The projection lies between distinct endpoints of the second edge.
                const Real fraction = secondProjection / (secondProjection - otherProjectionFromThird);
                return normSquared(fromFirst - secondEdge * fraction);
            }
            const Real thirdEdgeRegion =
                projectionFromSecond * otherProjectionFromThird - projectionFromThird * otherProjectionFromSecond;
            const Real projectionAlongThirdEdge = otherProjectionFromSecond - projectionFromSecond;
            const Real oppositeProjection = projectionFromThird - otherProjectionFromThird;
            if (thirdEdgeRegion <= 0 && projectionAlongThirdEdge >= 0 && oppositeProjection >= 0)
            {
                // Their sum is the squared length of the nonzero edge from second to third.
                const Real fraction = projectionAlongThirdEdge / (projectionAlongThirdEdge + oppositeProjection);
                return normSquared(fromSecond - (third - second) * fraction);
            }
            const Vec3 normal = cross(firstEdge, secondEdge);
            const Real planeProjection = dot(fromFirst, normal);
            // The caller has validated nondegenerate triangles.
            return planeProjection * planeProjection / normSquared(normal);
        }

        /// Builds the unit icosahedron with shared vertices and outward winding.
        void buildIcosahedron(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles)
        {
            const Real goldenRatio = 0.5 * (1 + std::sqrt(Real{5}));
            positions = {{-1, goldenRatio, 0}, {1, goldenRatio, 0}, {-1, -goldenRatio, 0}, {1, -goldenRatio, 0},
                         {0, -1, goldenRatio}, {0, 1, goldenRatio}, {0, -1, -goldenRatio}, {0, 1, -goldenRatio},
                         {goldenRatio, 0, -1}, {goldenRatio, 0, 1}, {-goldenRatio, 0, -1}, {-goldenRatio, 0, 1}};
            for (auto& position : positions)
            {
                position = normalizedOrZero(position);
            }
            constexpr int k_faces[][3] = {{0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
                                          {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
                                          {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
                                          {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1}};
            triangles.clear();
            for (const auto& face : k_faces)
            {
                appendTriangle(triangles, face[0], face[1], face[2]);
            }
        }

        /// Splits each triangle into four using one shared midpoint per undirected edge.
        void subdivideSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles)
        {
            constexpr std::size_t k_maxIndexCount = std::numeric_limits<int>::max();
            if (triangles.size() > k_maxIndexCount / 4)
            {
                throw std::length_error("Level-set surface triangles exceed the int index range.");
            }
            std::unordered_map<std::uint64_t, int> midpointIndices;
            std::vector<SurfaceTriangle> refined;
            refined.reserve(4 * triangles.size());
            const auto midpointIndex = [&](int first, int second)
            {
                const auto key = surfaceEdgeKey(first, second);
                const auto found = midpointIndices.find(key);
                if (found != midpointIndices.end())
                {
                    return found->second;
                }
                if (positions.size() == k_maxIndexCount)
                {
                    throw std::length_error("Level-set surface nodes exceed the int index range.");
                }
                const int midpointVertexIndex = static_cast<int>(positions.size());
                positions.push_back(0.5 * (positions[first] + positions[second]));
                midpointIndices.emplace(key, midpointVertexIndex);
                return midpointVertexIndex;
            };
            for (const auto& triangle : triangles)
            {
                const auto& vertexIndices = triangle.nodeIndices();
                const int firstMidpoint = midpointIndex(vertexIndices[0], vertexIndices[1]);
                const int secondMidpoint = midpointIndex(vertexIndices[1], vertexIndices[2]);
                const int thirdMidpoint = midpointIndex(vertexIndices[2], vertexIndices[0]);
                appendTriangle(refined, vertexIndices[0], firstMidpoint, thirdMidpoint);
                appendTriangle(refined, vertexIndices[1], secondMidpoint, firstMidpoint);
                appendTriangle(refined, vertexIndices[2], thirdMidpoint, secondMidpoint);
                appendTriangle(refined, firstMidpoint, secondMidpoint, thirdMidpoint);
            }
            triangles = std::move(refined);
        }
    } // namespace

    TriangleMesh::TriangleMesh() noexcept = default;

    TriangleMesh::TriangleMesh(std::vector<Vec3> positions, std::vector<SurfaceTriangle> triangles)
        : positions_(std::move(positions)), triangles_(std::move(triangles))
    {
        orientClosedSurfaceOutward();
        orderedTriangleIndices_.resize(triangles_.size());
        std::iota(orderedTriangleIndices_.begin(), orderedTriangleIndices_.end(), std::size_t{0});
        buildTriangleHierarchyNode(0, triangles_.size());
    }

    void TriangleMesh::loadOBJ(const std::string& fileName)
    {
        std::ifstream input(fileName);
        if (!input)
        {
            throw std::runtime_error("Cannot open OBJ file: " + fileName);
        }
        std::vector<Vec3> positions;
        std::vector<SurfaceTriangle> triangles;
        std::string line;
        std::size_t lineNumber = 0;
        while (std::getline(input, line))
        {
            ++lineNumber;
            std::istringstream record(line);
            std::string tag;
            record >> tag;
            if (tag == "v")
            {
                Vec3 point;
                if (!(record >> point.x >> point.y >> point.z) || !isFinite(point))
                {
                    throw std::invalid_argument("Invalid OBJ vertex at line " + std::to_string(lineNumber) + '.');
                }
                positions.push_back(point);
                if (positions.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                {
                    throw std::length_error("OBJ vertex count exceeds the int index range.");
                }
            }
            else if (tag == "f")
            {
                appendObjFace(triangles, record, static_cast<int>(positions.size()), lineNumber);
            }
        }
        if (input.bad())
        {
            throw std::runtime_error("Cannot read OBJ file: " + fileName);
        }
        *this = TriangleMesh(std::move(positions), std::move(triangles));
    }

    void TriangleMesh::refineSurfaceMesh()
    {
        if (triangles_.empty())
        {
            throw std::logic_error("Configure a triangle mesh before refining it.");
        }
        auto positions = positions_;
        auto triangles = triangles_;
        subdivideSurface(positions, triangles);
        *this = TriangleMesh(std::move(positions), std::move(triangles));
    }

    void TriangleMesh::appendObjFace(
        std::vector<SurfaceTriangle>& triangles, std::istringstream& record, int vertexCount, std::size_t lineNumber)
    {
        std::vector<int> faceVertexIndices;
        std::string token;
        while (record >> token && token.front() != '#')
        {
            const auto slash = token.find('/');
            const char* vertexIndexEnd = token.data() + (slash == std::string::npos ? token.size() : slash);
            int objVertexIndex = 0;
            const auto parsed = std::from_chars(token.data(), vertexIndexEnd, objVertexIndex);
            if (parsed.ec != std::errc{} || parsed.ptr != vertexIndexEnd || objVertexIndex == 0)
            {
                throw std::invalid_argument("Invalid OBJ vertex index at line " + std::to_string(lineNumber) + '.');
            }
            const int localVertexIndex = objVertexIndex > 0 ? objVertexIndex - 1 : vertexCount + objVertexIndex;
            if (localVertexIndex < 0 || localVertexIndex >= vertexCount)
            {
                throw std::out_of_range("OBJ vertex index is out of range at line " + std::to_string(lineNumber) + '.');
            }
            faceVertexIndices.push_back(localVertexIndex);
        }
        if (faceVertexIndices.size() < 3)
        {
            throw std::invalid_argument(
                "OBJ face needs at least three vertices at line " + std::to_string(lineNumber) + '.');
        }
        for (std::size_t corner = 1; corner + 1 < faceVertexIndices.size(); ++corner)
        {
            appendTriangle(
                triangles, faceVertexIndices.front(), faceVertexIndices[corner], faceVertexIndices[corner + 1]);
        }
    }

    bool TriangleMesh::containsDirectedEdge(const SurfaceTriangle& triangle, int first, int second) noexcept
    {
        const auto& indices = triangle.nodeIndices();
        return (indices[0] == first && indices[1] == second) || (indices[1] == first && indices[2] == second) ||
               (indices[2] == first && indices[0] == second);
    }

    void TriangleMesh::flipTriangle(SurfaceTriangle& triangle) noexcept
    {
        const auto& indices = triangle.nodeIndices();
        triangle.setNodeIndices({indices[0], indices[2], indices[1]});
    }

    void TriangleMesh::orientClosedSurfaceOutward()
    {
        constexpr std::size_t k_maxIndexCount = std::numeric_limits<int>::max();
        if (positions_.empty() || triangles_.empty())
        {
            throw std::invalid_argument("Triangle mesh requires vertices and triangles.");
        }
        if (positions_.size() > k_maxIndexCount || triangles_.size() > k_maxIndexCount)
        {
            throw std::length_error("Triangle mesh exceeds the int index range.");
        }
        std::vector<bool> usedPositions(positions_.size());
        std::unordered_map<std::uint64_t, std::array<int, 2>> incidentTriangles;
        for (int triangleIndex = 0; triangleIndex < static_cast<int>(triangles_.size()); ++triangleIndex)
        {
            const auto& triangle = triangles_[triangleIndex];
            const auto& nodeIndices = triangle.nodeIndices();
            if (!triangle.isValid())
            {
                throw std::invalid_argument("Triangle mesh contains invalid connectivity.");
            }
            for (const int vertexIndex : nodeIndices)
            {
                if (static_cast<std::size_t>(vertexIndex) >= positions_.size() || !isFinite(positions_[vertexIndex]))
                {
                    throw std::invalid_argument("Triangle mesh contains an invalid referenced vertex.");
                }
                usedPositions[vertexIndex] = true;
            }
            const Vec3 normal = cross(
                positions_[nodeIndices[1]] - positions_[nodeIndices[0]],
                positions_[nodeIndices[2]] - positions_[nodeIndices[0]]);
            if (!isFinite(normal) || !(normSquared(normal) > 0))
            {
                throw std::invalid_argument("Triangle mesh contains a degenerate triangle.");
            }
            for (int corner = 0; corner < 3; ++corner)
            {
                const int next = (corner + 1) % 3;
                const auto edge = surfaceEdgeKey(nodeIndices[corner], nodeIndices[next]);
                auto [entry, inserted] = incidentTriangles.try_emplace(edge, std::array<int, 2>{triangleIndex, -1});
                if (!inserted)
                {
                    if (entry->second[1] >= 0)
                    {
                        throw std::invalid_argument("Triangle mesh has an edge shared by more than two faces.");
                    }
                    entry->second[1] = triangleIndex;
                }
            }
        }
        if (std::find(usedPositions.begin(), usedPositions.end(), false) != usedPositions.end())
        {
            throw std::invalid_argument("Triangle mesh contains unused vertices.");
        }
        for (const auto& edge : incidentTriangles)
        {
            if (edge.second[1] < 0)
            {
                throw std::invalid_argument("Triangle mesh has an open boundary edge.");
            }
        }

        std::vector<bool> isTriangleOriented(triangles_.size());
        std::vector<int> connectedTriangleIndices;
        for (int startTriangleIndex = 0; startTriangleIndex < static_cast<int>(triangles_.size());
             ++startTriangleIndex)
        {
            if (isTriangleOriented[startTriangleIndex])
            {
                continue;
            }
            connectedTriangleIndices.clear();
            connectedTriangleIndices.push_back(startTriangleIndex);
            isTriangleOriented[startTriangleIndex] = true;
            const Vec3 volumeReferencePosition = positions_[triangles_[startTriangleIndex].nodeIndices()[0]];
            Real signedVolumeTimesSix = 0;
            for (std::size_t connectedTriangleRow = 0; connectedTriangleRow < connectedTriangleIndices.size();
                 ++connectedTriangleRow)
            {
                const int currentTriangleIndex = connectedTriangleIndices[connectedTriangleRow];
                const auto& nodeIndices = triangles_[currentTriangleIndex].nodeIndices();
                signedVolumeTimesSix +=
                    dot(positions_[nodeIndices[0]] - volumeReferencePosition,
                        cross(
                            positions_[nodeIndices[1]] - volumeReferencePosition,
                            positions_[nodeIndices[2]] - volumeReferencePosition
                        ));
                for (int corner = 0; corner < 3; ++corner)
                {
                    const int first = nodeIndices[corner];
                    const int second = nodeIndices[(corner + 1) % 3];
                    const auto& incident = incidentTriangles.at(surfaceEdgeKey(first, second));
                    const int adjacentTriangleIndex = incident[0] == currentTriangleIndex ? incident[1] : incident[0];
                    const bool sameWinding = containsDirectedEdge(triangles_[adjacentTriangleIndex], first, second);
                    if (!isTriangleOriented[adjacentTriangleIndex])
                    {
                        if (sameWinding)
                        {
                            flipTriangle(triangles_[adjacentTriangleIndex]);
                        }
                        isTriangleOriented[adjacentTriangleIndex] = true;
                        connectedTriangleIndices.push_back(adjacentTriangleIndex);
                    }
                    else if (sameWinding)
                    {
                        throw std::invalid_argument("Triangle mesh has inconsistent winding.");
                    }
                }
            }
            if (!isFinite(signedVolumeTimesSix) || signedVolumeTimesSix == 0)
            {
                throw std::invalid_argument("Triangle mesh shell must enclose nonzero volume.");
            }
            if (signedVolumeTimesSix < 0)
            {
                for (const int triangleIndex : connectedTriangleIndices)
                {
                    flipTriangle(triangles_[triangleIndex]);
                }
            }
        }
    }

    Vec3 TriangleMesh::computeTriangleCenter(std::size_t triangleIndex) const noexcept
    {
        const auto& vertexIndices = triangles_[triangleIndex].nodeIndices();
        return (positions_[vertexIndices[0]] + positions_[vertexIndices[1]] + positions_[vertexIndices[2]]) / 3;
    }

    std::size_t
    TriangleMesh::buildTriangleHierarchyNode(std::size_t orderedTriangleBegin, std::size_t orderedTriangleEnd)
    {
        BoundingVolumeNode hierarchyNode;
        hierarchyNode.orderedTriangleBegin_ = orderedTriangleBegin;
        hierarchyNode.triangleCount_ = orderedTriangleEnd - orderedTriangleBegin;
        hierarchyNode.minimum_ = positions_[triangles_[orderedTriangleIndices_[orderedTriangleBegin]].nodeIndices()[0]];
        hierarchyNode.maximum_ = hierarchyNode.minimum_;
        Real areaSum = 0;
        for (std::size_t orderedTriangleRow = orderedTriangleBegin; orderedTriangleRow < orderedTriangleEnd;
             ++orderedTriangleRow)
        {
            const auto& vertexIndices = triangles_[orderedTriangleIndices_[orderedTriangleRow]].nodeIndices();
            const Vec3& firstPoint = positions_[vertexIndices[0]];
            const Vec3& secondPoint = positions_[vertexIndices[1]];
            const Vec3& thirdPoint = positions_[vertexIndices[2]];
            const Vec3 triangleMinimum = componentMin(firstPoint, componentMin(secondPoint, thirdPoint));
            const Vec3 triangleMaximum = componentMax(firstPoint, componentMax(secondPoint, thirdPoint));
            hierarchyNode.minimum_ = componentMin(hierarchyNode.minimum_, triangleMinimum);
            hierarchyNode.maximum_ = componentMax(hierarchyNode.maximum_, triangleMaximum);
            const Vec3 areaNormal = 0.5 * cross(secondPoint - firstPoint, thirdPoint - firstPoint);
            const Real area = norm(areaNormal);
            hierarchyNode.areaNormal_ += areaNormal;
            hierarchyNode.areaCentroid_ += (area / 3) * (firstPoint + secondPoint + thirdPoint);
            areaSum += area;
        }
        // Every node covers at least one validated, nondegenerate triangle.
        hierarchyNode.areaCentroid_ /= areaSum;
        const std::size_t hierarchyNodeIndex = triangleHierarchy_.size();
        triangleHierarchy_.push_back(hierarchyNode);

        constexpr std::size_t k_trianglesPerLeaf = 8;
        if (hierarchyNode.triangleCount_ > k_trianglesPerLeaf)
        {
            const Vec3 extent = hierarchyNode.maximum_ - hierarchyNode.minimum_;
            constexpr Real k_farFieldDistanceFactor = 4;
            triangleHierarchy_[hierarchyNodeIndex].farFieldDistanceThreshold_ = k_farFieldDistanceFactor * norm(extent);
            const std::size_t axis = extent.x > extent.y && extent.x > extent.z ? 0 : (extent.y > extent.z ? 1 : 2);
            const auto orderedTriangleMiddle = orderedTriangleBegin + hierarchyNode.triangleCount_ / 2;
            std::nth_element(orderedTriangleIndices_.begin() + orderedTriangleBegin,
                             orderedTriangleIndices_.begin() + orderedTriangleMiddle,
                             orderedTriangleIndices_.begin() + orderedTriangleEnd,
                             [this, axis](std::size_t leftTriangleIndex, std::size_t rightTriangleIndex)
                             {
                                 return computeTriangleCenter(leftTriangleIndex)[axis] <
                                        computeTriangleCenter(rightTriangleIndex)[axis];
                             });
            const std::size_t leftChildIndex = buildTriangleHierarchyNode(orderedTriangleBegin, orderedTriangleMiddle);
            const std::size_t rightChildIndex = buildTriangleHierarchyNode(orderedTriangleMiddle, orderedTriangleEnd);
            triangleHierarchy_[hierarchyNodeIndex].leftChildIndex_ = leftChildIndex;
            triangleHierarchy_[hierarchyNodeIndex].rightChildIndex_ = rightChildIndex;
        }
        return hierarchyNodeIndex;
    }

    Real TriangleMesh::computeBoundingBoxDistanceSquared(const Vec3& queryPosition,
                                                         const BoundingVolumeNode& hierarchyNode) noexcept
    {
        const Vec3 boxOffset = componentMax(
            componentMax(hierarchyNode.minimum_ - queryPosition, queryPosition - hierarchyNode.maximum_), Vec3{});
        return normSquared(boxOffset);
    }

    Real TriangleMesh::computeNearestTriangleDistanceSquared(const Vec3& queryPosition,
                                                             std::size_t hierarchyNodeIndex,
                                                             Real boxDistanceSquared,
                                                             Real bestDistanceSquared) const noexcept
    {
        if (boxDistanceSquared > bestDistanceSquared)
        {
            return bestDistanceSquared;
        }
        const auto& hierarchyNode = triangleHierarchy_[hierarchyNodeIndex];
        if (hierarchyNode.leftChildIndex_ != 0)
        {
            std::size_t firstChildIndex = hierarchyNode.leftChildIndex_;
            std::size_t secondChildIndex = hierarchyNode.rightChildIndex_;
            Real firstBoxDistanceSquared =
                computeBoundingBoxDistanceSquared(queryPosition, triangleHierarchy_[firstChildIndex]);
            Real secondBoxDistanceSquared =
                computeBoundingBoxDistanceSquared(queryPosition, triangleHierarchy_[secondChildIndex]);
            if (secondBoxDistanceSquared < firstBoxDistanceSquared)
            {
                std::swap(firstChildIndex, secondChildIndex);
                std::swap(firstBoxDistanceSquared, secondBoxDistanceSquared);
            }
            bestDistanceSquared = computeNearestTriangleDistanceSquared(
                queryPosition, firstChildIndex, firstBoxDistanceSquared, bestDistanceSquared);
            return computeNearestTriangleDistanceSquared(
                queryPosition, secondChildIndex, secondBoxDistanceSquared, bestDistanceSquared);
        }
        for (std::size_t orderedTriangleRow = hierarchyNode.orderedTriangleBegin_;
             orderedTriangleRow < hierarchyNode.orderedTriangleBegin_ + hierarchyNode.triangleCount_;
             ++orderedTriangleRow)
        {
            const auto& vertexIndices = triangles_[orderedTriangleIndices_[orderedTriangleRow]].nodeIndices();
            bestDistanceSquared = std::min(bestDistanceSquared,
                                           pointTriangleDistanceSquared(queryPosition,
                                                                        positions_[vertexIndices[0]],
                                                                        positions_[vertexIndices[1]],
                                                                        positions_[vertexIndices[2]]));
        }
        return bestDistanceSquared;
    }

    Real TriangleMesh::computeOrientedSolidAngle(const Vec3& queryPosition,
                                                 std::size_t hierarchyNodeIndex) const noexcept
    {
        const auto& hierarchyNode = triangleHierarchy_[hierarchyNodeIndex];
        if (hierarchyNode.leftChildIndex_ != 0)
        {
            const Vec3 displacement = hierarchyNode.areaCentroid_ - queryPosition;
            const Real distance = norm(displacement);
            if (distance > hierarchyNode.farFieldDistanceThreshold_)
            {
                // The distance is positive in the far-field branch.
                return dot(hierarchyNode.areaNormal_, displacement) / (distance * distance * distance);
            }
            return computeOrientedSolidAngle(queryPosition, hierarchyNode.leftChildIndex_) +
                   computeOrientedSolidAngle(queryPosition, hierarchyNode.rightChildIndex_);
        }
        Real angle = 0;
        for (std::size_t orderedTriangleRow = hierarchyNode.orderedTriangleBegin_;
             orderedTriangleRow < hierarchyNode.orderedTriangleBegin_ + hierarchyNode.triangleCount_;
             ++orderedTriangleRow)
        {
            const auto& vertexIndices = triangles_[orderedTriangleIndices_[orderedTriangleRow]].nodeIndices();
            const Vec3 first = positions_[vertexIndices[0]] - queryPosition;
            const Vec3 second = positions_[vertexIndices[1]] - queryPosition;
            const Vec3 third = positions_[vertexIndices[2]] - queryPosition;
            const Real firstLength = norm(first);
            const Real secondLength = norm(second);
            const Real thirdLength = norm(third);
            const Real numerator = dot(first, cross(second, third));
            const Real denominator = firstLength * secondLength * thirdLength + dot(first, second) * thirdLength +
                                     dot(second, third) * firstLength + dot(third, first) * secondLength;
            angle += 2 * std::atan2(numerator, denominator);
        }
        return angle;
    }

    void TriangleMesh::samplingBounds(Vec3& minimum, Vec3& maximum) const
    {
        if (triangleHierarchy_.empty())
        {
            throw std::logic_error("Configure a triangle mesh before building its level-set grid.");
        }
        minimum = triangleHierarchy_.front().minimum_;
        maximum = triangleHierarchy_.front().maximum_;
    }

    Real TriangleMesh::evaluateSignedDistance(const Vec3& queryPosition) const
    {
        const Real rootBoxDistanceSquared =
            computeBoundingBoxDistanceSquared(queryPosition, triangleHierarchy_.front());
        const Real distance = std::sqrt(computeNearestTriangleDistanceSquared(
            queryPosition, 0, rootBoxDistanceSquared, std::numeric_limits<Real>::infinity()));
        if (distance == 0)
        {
            return 0;
        }
        // A closed mesh cannot contain a point outside its root bounding box.
        if (rootBoxDistanceSquared > 0)
        {
            return distance;
        }
        return computeOrientedSolidAngle(queryPosition, 0) > k_twoPi ? -distance : distance;
    }

    void
    TriangleMesh::sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real) const
    {
        positions = positions_;
        triangles = triangles_;
    }

    namespace
    {
        /// Builds the same right-handed tangent frame for planes and circular rims.
        void buildWallTangentFrame(Vec3& first, Vec3& second, const Vec3& normal) noexcept
        {
            first =
                std::abs(normal.x) > std::abs(normal.z) ? Vec3{-normal.y, normal.x, 0} : Vec3{0, -normal.z, normal.y};
            first = normalizedOrZero(first);
            second = cross(normal, first);
        }

        /// Returns the unit axis and length of a wall with two distinct finite rim centers.
        Vec3 computeWallAxisDirection(Real& axialLength, const Vec3& bottomCapCenter, const Vec3& topCapCenter)
        {
            const Vec3 direction = topCapCenter - bottomCapCenter;
            axialLength = std::hypot(direction.x, direction.y, direction.z);
            if (!isFinite(axialLength) || axialLength <= k_defaultTolerance)
            {
                throw std::invalid_argument("Wall rim centers must define a finite nonzero axis.");
            }
            // The validated axial length is greater than the length tolerance.
            return direction / axialLength;
        }

        /// Bounds two circular rims in an arbitrary orientation, including a zero-radius apex.
        void wallRimBounds(
            Vec3& minimum,
            Vec3& maximum,
            const Vec3& bottomCapCenter,
            const Vec3& topCapCenter,
            const Vec3& axisDirection,
            Real bottomRadius,
            Real topRadius) noexcept
        {
            // The projected rim radius uses the two transverse components of the wall direction.
            const Vec3 radialFactor{
                std::hypot(axisDirection.y, axisDirection.z), std::hypot(axisDirection.x, axisDirection.z),
                std::hypot(axisDirection.x, axisDirection.y)
            };
            minimum =
                componentMin(bottomCapCenter - bottomRadius * radialFactor, topCapCenter - topRadius * radialFactor);
            maximum =
                componentMax(bottomCapCenter + bottomRadius * radialFactor, topCapCenter + topRadius * radialFactor);
        }

        /// Checks that a capped two-rim surface can store four triangles per segment.
        void validateWallSegmentCount(int circumferentialSegmentCount)
        {
            if (circumferentialSegmentCount < 3)
            {
                throw std::invalid_argument("A circular wall requires at least three circumferential segments.");
            }
            if (circumferentialSegmentCount > std::numeric_limits<int>::max() / 4)
            {
                throw std::length_error("Wall triangle count exceeds the surface index range.");
            }
        }

        /// Returns the radial unit direction of one rim vertex.
        Vec3 computeRimRadialDirection(const Vec3& first,
                                       const Vec3& second,
                                       int segmentIndex,
                                       int circumferentialSegmentCount) noexcept
        {
            // The circumferential segment count is at least three.
            const Real angle = k_twoPi * segmentIndex / circumferentialSegmentCount;
            return std::cos(angle) * first + std::sin(angle) * second;
        }
    } // namespace

    PlaneWall::PlaneWall(const Vec3& outwardNormal, Real sideLength)
    {
        setParameter(outwardNormal, sideLength);
    }

    void PlaneWall::setParameter(const Vec3& outwardNormal, Real sideLength)
    {
        const Real length = std::hypot(outwardNormal.x, outwardNormal.y, outwardNormal.z);
        if (!isFinite(length) || length <= k_defaultTolerance || !isFinite(sideLength) || sideLength <= 0)
        {
            throw std::invalid_argument(
                "Plane wall requires a finite nonzero normal and a positive finite side length.");
        }
        // The normal has finite length larger than the length tolerance.
        outwardNormal_ = outwardNormal / length;
        sideLength_ = sideLength;
        clearBuiltGeometry();
    }

    bool PlaneWall::isFixedByDefault() const noexcept
    {
        return true;
    }

    void PlaneWall::samplingBounds(Vec3& minimum, Vec3& maximum) const
    {
        Vec3 first, second;
        buildWallTangentFrame(first, second, outwardNormal_);
        for (int axis = 0; axis < 3; ++axis)
        {
            // Sample at least one side length along each axis, including the normal to an axis-aligned wall.
            maximum[axis] = 0.5 * sideLength_ * std::max(Real{1}, std::abs(first[axis]) + std::abs(second[axis]));
        }
        minimum = -maximum;
    }

    Real PlaneWall::evaluateSignedDistance(const Vec3& position) const
    {
        return dot(position, outwardNormal_);
    }

    void PlaneWall::sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real) const
    {
        Vec3 first, second;
        buildWallTangentFrame(first, second, outwardNormal_);
        first *= 0.5 * sideLength_;
        second *= 0.5 * sideLength_;
        positions = {-first - second, first - second, first + second, -first + second};
        appendTriangle(triangles, 0, 1, 2);
        appendTriangle(triangles, 0, 2, 3);
    }

    BoxWall::BoxWall(const Vec3& dimensions)
    {
        setParameter(dimensions);
    }

    void BoxWall::setParameter(const Vec3& dimensions)
    {
        if (!isFinite(dimensions) || dimensions.x <= 0 || dimensions.y <= 0 || dimensions.z <= 0)
        {
            throw std::invalid_argument("Box dimensions must be positive and finite.");
        }
        dimensions_ = dimensions;
        clearBuiltGeometry();
    }

    const Vec3& BoxWall::dimensions() const noexcept
    {
        return dimensions_;
    }

    bool BoxWall::isFixedByDefault() const noexcept
    {
        return true;
    }

    void BoxWall::samplingBounds(Vec3& minimum, Vec3& maximum) const
    {
        maximum = 0.5 * dimensions_;
        minimum = -maximum;
    }

    Real BoxWall::evaluateSignedDistance(const Vec3& position) const
    {
        const Vec3 halfDimensions = 0.5 * dimensions_;
        const Vec3 signedAxisOffsets{
            std::abs(position.x) - halfDimensions.x, std::abs(position.y) - halfDimensions.y,
            std::abs(position.z) - halfDimensions.z
        };
        const Vec3 outside = componentMax(signedAxisOffsets, Vec3::zero());
        const Real insideDistance =
            std::min(Real{0}, std::max({signedAxisOffsets.x, signedAxisOffsets.y, signedAxisOffsets.z}));
        return std::hypot(outside.x, outside.y, outside.z) + insideDistance;
    }

    void BoxWall::sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real) const
    {
        const Vec3 halfDimensions = 0.5 * dimensions_;
        positions = {{-halfDimensions.x, -halfDimensions.y, -halfDimensions.z},
                     {halfDimensions.x, -halfDimensions.y, -halfDimensions.z},
                     {halfDimensions.x, halfDimensions.y, -halfDimensions.z},
                     {-halfDimensions.x, halfDimensions.y, -halfDimensions.z},
                     {-halfDimensions.x, -halfDimensions.y, halfDimensions.z},
                     {halfDimensions.x, -halfDimensions.y, halfDimensions.z},
                     {halfDimensions.x, halfDimensions.y, halfDimensions.z},
                     {-halfDimensions.x, halfDimensions.y, halfDimensions.z}};
        constexpr int k_faces[][3] = {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4},
                                      {3, 7, 6}, {3, 6, 2}, {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5}};
        for (const auto& face : k_faces)
        {
            appendTriangle(triangles, face[0], face[1], face[2]);
        }
    }

    void BoxParticle::setTargetSurfaceSpacing(Real targetSurfaceSpacing)
    {
        if (!isFinite(targetSurfaceSpacing) || targetSurfaceSpacing <= 0)
        {
            throw std::invalid_argument("Box surface spacing must be positive and finite.");
        }
        targetSurfaceSpacing_ = targetSurfaceSpacing;
        clearBuiltGeometry();
    }

    Real BoxParticle::meanSurfaceNodeArea() const noexcept
    {
        const Vec3& boxDimensions = dimensions();
        // A shape whose surface has not yet been built has no mean nodal area.
        return surfaceNodes().empty() ? 0
                                      : 2 *
                                            (boxDimensions.x * boxDimensions.y + boxDimensions.x * boxDimensions.z +
                                             boxDimensions.y * boxDimensions.z) /
                                            static_cast<Real>(surfaceNodes().size());
    }

    bool BoxParticle::isFixedByDefault() const noexcept
    {
        return false;
    }

    void BoxParticle::sampleSurface(
        std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing) const
    {
        const Vec3& boxDimensions = dimensions();
        const Real surfaceSpacing = targetSurfaceSpacing_ > 0 ? targetSurfaceSpacing_ : sdfGridSpacing;
        // Explicit surface spacing and the SDF grid spacing are both positive.
        const Vec3 subdivisions{
            std::max(Real{1}, std::ceil(boxDimensions.x / surfaceSpacing)),
            std::max(Real{1}, std::ceil(boxDimensions.y / surfaceSpacing)),
            std::max(Real{1}, std::ceil(boxDimensions.z / surfaceSpacing))
        };
        const Real triangleCount =
            4 * (subdivisions.x * subdivisions.y + subdivisions.x * subdivisions.z + subdivisions.y * subdivisions.z);
        if (triangleCount > std::numeric_limits<int>::max())
        {
            throw std::length_error("Box triangle count exceeds the surface index range.");
        }
        const int subdivisionsX = static_cast<int>(subdivisions.x);
        const int subdivisionsY = static_cast<int>(subdivisions.y);
        const int subdivisionsZ = static_cast<int>(subdivisions.z);
        // All three subdivision counts are at least one.
        const Vec3 steps{
            boxDimensions.x / subdivisionsX, boxDimensions.y / subdivisionsY, boxDimensions.z / subdivisionsZ};
        const Vec3 halfDimensions = 0.5 * boxDimensions;
        const int planeVertexCount = (subdivisionsX + 1) * (subdivisionsY + 1);
        const int ringVertexCount = 2 * (subdivisionsX + subdivisionsY);
        positions.reserve(2 * planeVertexCount + (subdivisionsZ - 1) * ringVertexCount);
        triangles.reserve(static_cast<std::size_t>(triangleCount));
        for (int z = 0; z <= subdivisionsZ; ++z)
        {
            for (int y = 0; y <= subdivisionsY; ++y)
            {
                const bool fullRow = z == 0 || z == subdivisionsZ || y == 0 || y == subdivisionsY;
                for (int x = 0; x <= subdivisionsX; x += fullRow ? 1 : subdivisionsX)
                {
                    positions.push_back(-halfDimensions + Vec3{x * steps.x, y * steps.y, z * steps.z});
                }
            }
        }

        // The two full planes and intermediate perimeter rings share all edge and corner nodes.
        const auto surfaceVertexIndex = [&](int x, int y, int z)
        {
            if (z == 0 || z == subdivisionsZ)
            {
                const int planeVertexBegin = z == 0 ? 0 : planeVertexCount + (subdivisionsZ - 1) * ringVertexCount;
                return planeVertexBegin + y * (subdivisionsX + 1) + x;
            }
            const int ringVertexBegin = planeVertexCount + (z - 1) * ringVertexCount;
            if (y == 0)
            {
                return ringVertexBegin + x;
            }
            const int rowVertexBegin = ringVertexBegin + subdivisionsX + 1 + 2 * (y - 1);
            return rowVertexBegin + (y == subdivisionsY ? x : static_cast<int>(x != 0));
        };
        const auto appendQuad = [&](int a, int b, int c, int d, bool reverse)
        {
            appendTriangle(triangles, a, reverse ? c : b, reverse ? b : c);
            appendTriangle(triangles, a, reverse ? d : c, reverse ? c : d);
        };
        for (int x = 0; x < subdivisionsX; ++x)
        {
            for (int y = 0; y < subdivisionsY; ++y)
            {
                appendQuad(surfaceVertexIndex(x, y, 0),
                           surfaceVertexIndex(x + 1, y, 0),
                           surfaceVertexIndex(x + 1, y + 1, 0),
                           surfaceVertexIndex(x, y + 1, 0),
                           true);
                appendQuad(surfaceVertexIndex(x, y, subdivisionsZ),
                           surfaceVertexIndex(x + 1, y, subdivisionsZ),
                           surfaceVertexIndex(x + 1, y + 1, subdivisionsZ),
                           surfaceVertexIndex(x, y + 1, subdivisionsZ),
                           false);
            }
        }
        for (int x = 0; x < subdivisionsX; ++x)
        {
            for (int z = 0; z < subdivisionsZ; ++z)
            {
                appendQuad(surfaceVertexIndex(x, 0, z),
                           surfaceVertexIndex(x + 1, 0, z),
                           surfaceVertexIndex(x + 1, 0, z + 1),
                           surfaceVertexIndex(x, 0, z + 1),
                           false);
                appendQuad(surfaceVertexIndex(x, subdivisionsY, z),
                           surfaceVertexIndex(x + 1, subdivisionsY, z),
                           surfaceVertexIndex(x + 1, subdivisionsY, z + 1),
                           surfaceVertexIndex(x, subdivisionsY, z + 1),
                           true);
            }
        }
        for (int y = 0; y < subdivisionsY; ++y)
        {
            for (int z = 0; z < subdivisionsZ; ++z)
            {
                appendQuad(surfaceVertexIndex(0, y, z),
                           surfaceVertexIndex(0, y + 1, z),
                           surfaceVertexIndex(0, y + 1, z + 1),
                           surfaceVertexIndex(0, y, z + 1),
                           true);
                appendQuad(surfaceVertexIndex(subdivisionsX, y, z),
                           surfaceVertexIndex(subdivisionsX, y + 1, z),
                           surfaceVertexIndex(subdivisionsX, y + 1, z + 1),
                           surfaceVertexIndex(subdivisionsX, y, z + 1),
                           false);
            }
        }
    }

    CylinderWall::CylinderWall(const Vec3& bottomCapCenter, const Vec3& topCapCenter, Real radius)
    {
        setParameter(bottomCapCenter, topCapCenter, radius);
    }

    void CylinderWall::setParameter(const Vec3& bottomCapCenter, const Vec3& topCapCenter, Real radius)
    {
        if (!isFinite(radius) || radius <= 0)
        {
            throw std::invalid_argument("Cylinder wall radius must be positive and finite.");
        }
        Real axialLength;
        const Vec3 axis = computeWallAxisDirection(axialLength, bottomCapCenter, topCapCenter);
        bottomCapCenter_ = bottomCapCenter;
        topCapCenter_ = topCapCenter;
        axisDirection_ = axis;
        axialLength_ = axialLength;
        radius_ = radius;
        clearBuiltGeometry();
    }

    void CylinderWall::setCircumferentialSegments(int circumferentialSegmentCount)
    {
        validateWallSegmentCount(circumferentialSegmentCount);
        circumferentialSegmentCount_ = circumferentialSegmentCount;
        clearBuiltGeometry();
    }

    bool CylinderWall::isFixedByDefault() const noexcept
    {
        return true;
    }

    void CylinderWall::samplingBounds(Vec3& minimum, Vec3& maximum) const
    {
        wallRimBounds(minimum, maximum, bottomCapCenter_, topCapCenter_, axisDirection_, radius_, radius_);
    }

    Real CylinderWall::evaluateSignedDistance(const Vec3& position) const
    {
        const Vec3 offsetFromBottomCenter = position - bottomCapCenter_;
        const Real axial = dot(offsetFromBottomCenter, axisDirection_);
        const Vec3 radial = offsetFromBottomCenter - axial * axisDirection_;
        const Real sideDistance = std::hypot(radial.x, radial.y, radial.z) - radius_;
        const Real capDistance = std::max(-axial, axial - axialLength_);
        return std::hypot(std::max(Real{0}, sideDistance), std::max(Real{0}, capDistance)) +
               std::min(Real{0}, std::max(sideDistance, capDistance));
    }

    void
    CylinderWall::sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real) const
    {
        Vec3 first, second;
        buildWallTangentFrame(first, second, axisDirection_);
        positions.reserve(2 * circumferentialSegmentCount_ + 2);
        triangles.reserve(4 * circumferentialSegmentCount_);
        for (int segmentIndex = 0; segmentIndex < circumferentialSegmentCount_; ++segmentIndex)
        {
            const Vec3 radial =
                radius_ * computeRimRadialDirection(first, second, segmentIndex, circumferentialSegmentCount_);
            positions.push_back(bottomCapCenter_ + radial);
            positions.push_back(topCapCenter_ + radial);
        }
        const int bottomCenterIndex = 2 * circumferentialSegmentCount_;
        const int topCenterIndex = bottomCenterIndex + 1;
        positions.push_back(bottomCapCenter_);
        positions.push_back(topCapCenter_);
        for (int segmentIndex = 0; segmentIndex < circumferentialSegmentCount_; ++segmentIndex)
        {
            const int bottom = 2 * segmentIndex;
            const int nextBottom = 2 * ((segmentIndex + 1) % circumferentialSegmentCount_);
            appendTriangle(triangles, bottom, nextBottom, nextBottom + 1);
            appendTriangle(triangles, bottom, nextBottom + 1, bottom + 1);
            appendTriangle(triangles, bottomCenterIndex, nextBottom, bottom);
            appendTriangle(triangles, topCenterIndex, bottom + 1, nextBottom + 1);
        }
    }

    ConeWall::ConeWall(const Vec3& bottomCapCenter, const Vec3& topCapCenter, Real bottomRadius, Real topRadius)
    {
        setParameter(bottomCapCenter, topCapCenter, bottomRadius, topRadius);
    }

    void
    ConeWall::setParameter(const Vec3& bottomCapCenter, const Vec3& topCapCenter, Real bottomRadius, Real topRadius)
    {
        if (!isFinite(bottomRadius) || !isFinite(topRadius) || bottomRadius < 0 || topRadius < 0 ||
            std::max(bottomRadius, topRadius) <= k_defaultTolerance)
        {
            throw std::invalid_argument("A cone wall requires two finite nonnegative radii and at least one rim.");
        }
        Real axialLength;
        const Vec3 axis = computeWallAxisDirection(axialLength, bottomCapCenter, topCapCenter);
        bottomCapCenter_ = bottomCapCenter;
        topCapCenter_ = topCapCenter;
        axisDirection_ = axis;
        axialLength_ = axialLength;
        bottomRadius_ = bottomRadius;
        topRadius_ = topRadius;
        clearBuiltGeometry();
    }

    void ConeWall::setCircumferentialSegments(int circumferentialSegmentCount)
    {
        validateWallSegmentCount(circumferentialSegmentCount);
        circumferentialSegmentCount_ = circumferentialSegmentCount;
        clearBuiltGeometry();
    }

    bool ConeWall::isFixedByDefault() const noexcept
    {
        return true;
    }

    void ConeWall::samplingBounds(Vec3& minimum, Vec3& maximum) const
    {
        wallRimBounds(minimum, maximum, bottomCapCenter_, topCapCenter_, axisDirection_, bottomRadius_, topRadius_);
    }

    Real ConeWall::evaluateSignedDistance(const Vec3& position) const
    {
        const Vec3 offsetFromBottomCenter = position - bottomCapCenter_;
        const Real axial = dot(offsetFromBottomCenter, axisDirection_);
        const Vec3 radialOffset = offsetFromBottomCenter - axial * axisDirection_;
        const Real radial = std::hypot(radialOffset.x, radialOffset.y, radialOffset.z);
        const Real radiusChange = topRadius_ - bottomRadius_;
        const Real slant = std::hypot(radiusChange, axialLength_);
        // Distinct rim centers give the sloping side a positive length.
        const Real radialSlope = radiusChange / slant;
        const Real axialSlope = axialLength_ / slant;
        const Real toSide = std::clamp((radial - bottomRadius_) * radialSlope + axial * axialSlope, Real{0}, slant);
        const Real sideDistance =
            std::hypot(radial - bottomRadius_ - toSide * radialSlope, axial - toSide * axialSlope);
        const bool lowerHalf = axial < 0.5 * axialLength_;
        const Real capRadius = lowerHalf ? bottomRadius_ : topRadius_;
        const Real capAxialOffset = lowerHalf ? axial : axial - axialLength_;
        const Real capDistance = std::hypot(std::max(Real{0}, radial - capRadius), capAxialOffset);
        // The signed perpendicular distance to the extended side is negative inside the frustum.
        const bool inside =
            axial > 0 && axial < axialLength_ && (radial - bottomRadius_) * axialSlope < axial * radialSlope;
        const Real distance = std::min(sideDistance, capDistance);
        return inside ? -distance : distance;
    }

    void ConeWall::sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real) const
    {
        Vec3 first, second;
        buildWallTangentFrame(first, second, axisDirection_);
        const bool hasBottomRing = bottomRadius_ > k_defaultTolerance;
        const bool hasTopRing = topRadius_ > k_defaultTolerance;
        const auto appendRing = [&](const Vec3& center, Real radius)
        {
            for (int segmentIndex = 0; segmentIndex < circumferentialSegmentCount_; ++segmentIndex)
            {
                const Vec3 radial =
                    radius * computeRimRadialDirection(first, second, segmentIndex, circumferentialSegmentCount_);
                positions.push_back(center + radial);
            }
        };
        const int topBegin = hasBottomRing ? circumferentialSegmentCount_ : 0;
        if (hasBottomRing)
        {
            appendRing(bottomCapCenter_, bottomRadius_);
        }
        if (hasTopRing)
        {
            appendRing(topCapCenter_, topRadius_);
        }
        const int apex = static_cast<int>(positions.size());
        if (!hasBottomRing || !hasTopRing)
        {
            positions.push_back(hasBottomRing ? topCapCenter_ : bottomCapCenter_);
        }
        for (int segmentIndex = 0; segmentIndex < circumferentialSegmentCount_; ++segmentIndex)
        {
            const int nextSegmentIndex = (segmentIndex + 1) % circumferentialSegmentCount_;
            if (hasBottomRing && hasTopRing)
            {
                appendTriangle(triangles, segmentIndex, nextSegmentIndex, topBegin + nextSegmentIndex);
                appendTriangle(triangles, segmentIndex, topBegin + nextSegmentIndex, topBegin + segmentIndex);
            }
            else if (hasBottomRing)
            {
                appendTriangle(triangles, segmentIndex, nextSegmentIndex, apex);
            }
            else
            {
                appendTriangle(triangles, apex, topBegin + nextSegmentIndex, topBegin + segmentIndex);
            }
        }
        if (hasBottomRing)
        {
            const int center = static_cast<int>(positions.size());
            positions.push_back(bottomCapCenter_);
            for (int segmentIndex = 0; segmentIndex < circumferentialSegmentCount_; ++segmentIndex)
            {
                appendTriangle(triangles, center, (segmentIndex + 1) % circumferentialSegmentCount_, segmentIndex);
            }
        }
        if (hasTopRing)
        {
            const int center = static_cast<int>(positions.size());
            positions.push_back(topCapCenter_);
            for (int segmentIndex = 0; segmentIndex < circumferentialSegmentCount_; ++segmentIndex)
            {
                appendTriangle(triangles,
                               center,
                               topBegin + segmentIndex,
                               topBegin + (segmentIndex + 1) % circumferentialSegmentCount_);
            }
        }
    }

    void ConvexPolyhedron::setTargetSurfaceSpacing(Real targetSurfaceSpacing)
    {
        if (!(targetSurfaceSpacing > 0) || !std::isfinite(targetSurfaceSpacing))
        {
            throw std::invalid_argument("Polyhedron surface spacing must be positive and finite.");
        }
        if (vertices_.empty())
        {
            throw std::logic_error("Set the polyhedron parameters before setting its surface spacing.");
        }
        targetSurfaceSpacing_ = targetSurfaceSpacing;
        clearBuiltGeometry();
    }

    void ConvexPolyhedron::setPolyhedron(std::vector<Vec3> vertices, std::vector<SurfaceTriangle> triangles)
    {
        if (vertices.size() < 4 || triangles.size() < 4)
        {
            throw std::invalid_argument("A closed polyhedron requires at least four vertices and four triangles.");
        }

        Vec3 minimum = vertices.front();
        Vec3 maximum = vertices.front();
        Vec3 interiorPoint{};
        for (const Vec3& vertex : vertices)
        {
            if (!std::isfinite(vertex.x) || !std::isfinite(vertex.y) || !std::isfinite(vertex.z))
            {
                throw std::invalid_argument("Polyhedron vertices must be finite.");
            }
            minimum = componentMin(minimum, vertex);
            maximum = componentMax(maximum, vertex);
            interiorPoint += vertex;
        }
        // The boundary contains at least four vertices.
        interiorPoint /= static_cast<Real>(vertices.size());

        std::vector<Vec3> outwardTriangleNormals;
        outwardTriangleNormals.reserve(triangles.size());
        for (SurfaceTriangle& triangle : triangles)
        {
            const auto& indices = triangle.nodeIndices();
            if (!triangle.isValid() ||
                static_cast<std::size_t>(std::max({indices[0], indices[1], indices[2]})) >= vertices.size())
            {
                throw std::invalid_argument("Polyhedron triangle indices must identify distinct vertices.");
            }

            const Vec3& firstVertex = vertices[indices[0]];
            Vec3 normal = cross(vertices[indices[1]] - firstVertex, vertices[indices[2]] - firstVertex);
            const Real faceOrientation = dot(normal, firstVertex - interiorPoint);
            if (faceOrientation == 0)
            {
                throw std::invalid_argument("Polyhedron triangles must have nonzero area and bound a volume.");
            }
            if (faceOrientation < 0)
            {
                const int outwardIndices[3] = {indices[0], indices[2], indices[1]};
                triangle.setNodeIndices(outwardIndices);
                normal = -normal;
            }
            outwardTriangleNormals.push_back(normal);
        }

        vertices_ = std::move(vertices);
        triangles_ = std::move(triangles);
        outwardTriangleNormals_ = std::move(outwardTriangleNormals);
        minimum_ = minimum;
        maximum_ = maximum;
        targetSurfaceSpacing_ = 0;
        clearBuiltGeometry();
    }

    void ConvexPolyhedron::setRegularPrism(Real circumradius, Real height, int sideCount)
    {
        if (!(circumradius > 0) || !std::isfinite(circumradius) || !(height > 0) || !std::isfinite(height) ||
            sideCount < 3)
        {
            throw std::invalid_argument("Prism needs positive finite dimensions and at least three sides.");
        }
        // A regular prism has four triangles per side, except for two missing triangles on each cap.
        constexpr int k_maximumSideCount = 500001;
        if (sideCount > k_maximumSideCount)
        {
            throw std::length_error("The prism exceeds the polyhedron surface triangle limit.");
        }

        std::vector<Vec3> vertices;
        std::vector<SurfaceTriangle> triangles;
        vertices.reserve(2 * sideCount);
        triangles.reserve(4 * sideCount - 4);

        for (int cap = 0; cap < 2; ++cap)
        {
            const Real z = (cap - 0.5) * height;
            for (int side = 0; side < sideCount; ++side)
            {
                // The prism has at least three sides.
                const Real angle = k_twoPi * side / sideCount;
                vertices.emplace_back(circumradius * std::cos(angle), circumradius * std::sin(angle), z);
            }
        }

        for (int side = 1; side < sideCount - 1; ++side)
        {
            appendTriangle(triangles, 0, side + 1, side);
            appendTriangle(triangles, sideCount, sideCount + side, sideCount + side + 1);
        }
        for (int side = 0; side < sideCount; ++side)
        {
            // The prism has at least three sides.
            const int nextSide = (side + 1) % sideCount;
            appendTriangle(triangles, side, nextSide, sideCount + nextSide);
            appendTriangle(triangles, side, sideCount + nextSide, sideCount + side);
        }

        setPolyhedron(std::move(vertices), std::move(triangles));
    }

    void ConvexPolyhedron::setRegularPolyhedron(std::vector<Vec3> vertices, Real circumradius)
    {
        if (!(circumradius > 0) || !std::isfinite(circumradius))
        {
            throw std::invalid_argument("Polyhedron circumradius must be positive and finite.");
        }
        auto triangles = triangulateRegularPolyhedronFacets(vertices);
        for (Vec3& vertex : vertices)
        {
            // Each canonical vertex has a nonzero length.
            vertex *= circumradius / norm(vertex);
        }
        setPolyhedron(std::move(vertices), std::move(triangles));
    }

    void ConvexPolyhedron::samplingBounds(Vec3& minimum, Vec3& maximum) const
    {
        if (vertices_.empty())
        {
            throw std::logic_error("Set the polyhedron parameters before building its level-set grid.");
        }
        minimum = minimum_;
        maximum = maximum_;
    }

    Real ConvexPolyhedron::evaluateSignedDistance(const Vec3& position) const
    {
        Real minimumTriangleDistanceSquared = std::numeric_limits<Real>::infinity();
        bool isOutsidePolyhedron = false;
        for (std::size_t triangleIndex = 0; triangleIndex < triangles_.size(); ++triangleIndex)
        {
            const auto& indices = triangles_[triangleIndex].nodeIndices();
            const Vec3& firstVertex = vertices_[indices[0]];
            minimumTriangleDistanceSquared = std::min(
                minimumTriangleDistanceSquared,
                pointTriangleDistanceSquared(position, firstVertex, vertices_[indices[1]], vertices_[indices[2]]));
            isOutsidePolyhedron =
                isOutsidePolyhedron || dot(outwardTriangleNormals_[triangleIndex], position - firstVertex) > 0;
        }
        const Real distance = std::sqrt(minimumTriangleDistanceSquared);
        return isOutsidePolyhedron ? distance : -distance;
    }

    void ConvexPolyhedron::sampleSurface(
        std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing) const
    {
        positions = vertices_;
        triangles = triangles_;

        Real maximumEdgeLengthSquared = 0;
        for (const SurfaceTriangle& triangle : triangles)
        {
            const auto& indices = triangle.nodeIndices();
            const Vec3& firstVertex = positions[indices[0]];
            const Vec3& secondVertex = positions[indices[1]];
            const Vec3& thirdVertex = positions[indices[2]];
            maximumEdgeLengthSquared = std::max(
                {maximumEdgeLengthSquared, normSquared(secondVertex - firstVertex),
                 normSquared(thirdVertex - secondVertex), normSquared(firstVertex - thirdVertex)});
        }
        Real maximumEdgeLength = std::sqrt(maximumEdgeLengthSquared);
        const Real targetSurfaceSpacing = targetSurfaceSpacing_ > 0 ? targetSurfaceSpacing_ : sdfGridSpacing;
        constexpr std::size_t k_maximumTriangleCount = 2'000'000;
        std::size_t projectedTriangleCount = triangles.size();
        int subdivisionCount = 0;
        while (maximumEdgeLength > targetSurfaceSpacing)
        {
            if (projectedTriangleCount > k_maximumTriangleCount / 4)
            {
                throw std::length_error("Polyhedron surface exceeds two million triangles.");
            }
            maximumEdgeLength *= 0.5;
            projectedTriangleCount *= 4;
            ++subdivisionCount;
        }
        for (int subdivisionIndex = 0; subdivisionIndex < subdivisionCount; ++subdivisionIndex)
        {
            subdivideSurface(positions, triangles);
        }
    }

    std::vector<SurfaceTriangle> ConvexPolyhedron::triangulateRegularPolyhedronFacets(
        const std::vector<Vec3>& vertices)
    {
        if (vertices.size() < 4 || vertices.size() > 64)
        {
            throw std::invalid_argument("A regular polyhedron requires between four and 64 canonical vertices.");
        }
        const int vertexCount = static_cast<int>(vertices.size());

        constexpr Real k_planeTolerance = 128 * std::numeric_limits<Real>::epsilon();
        std::vector<std::uint64_t> facetMasks;
        std::vector<SurfaceTriangle> triangles;

        for (int first = 0; first < vertexCount - 2; ++first)
        {
            for (int second = first + 1; second < vertexCount - 1; ++second)
            {
                for (int third = second + 1; third < vertexCount; ++third)
                {
                    Vec3 normal = cross(vertices[second] - vertices[first], vertices[third] - vertices[first]);
                    const Real normalLength = norm(normal);
                    if (normalLength <= k_planeTolerance)
                    {
                        continue;
                    }
                    // The facet normal has positive length.
                    normal /= normalLength;

                    bool hasPositiveSide = false;
                    bool hasNegativeSide = false;
                    std::uint64_t facetMask = 0;
                    for (int vertexIndex = 0; vertexIndex < vertexCount; ++vertexIndex)
                    {
                        const Real distance = dot(normal, vertices[vertexIndex] - vertices[first]);
                        hasPositiveSide = hasPositiveSide || distance > k_planeTolerance;
                        hasNegativeSide = hasNegativeSide || distance < -k_planeTolerance;
                        if (std::abs(distance) <= k_planeTolerance)
                        {
                            facetMask |= std::uint64_t{1} << vertexIndex;
                        }
                    }
                    if ((hasPositiveSide && hasNegativeSide) ||
                        std::find(facetMasks.begin(), facetMasks.end(), facetMask) != facetMasks.end())
                    {
                        continue;
                    }
                    facetMasks.push_back(facetMask);

                    std::vector<int> facetVertexIndices;
                    Vec3 facetCenter{};
                    for (int vertexIndex = 0; vertexIndex < vertexCount; ++vertexIndex)
                    {
                        if (facetMask & (std::uint64_t{1} << vertexIndex))
                        {
                            facetVertexIndices.push_back(vertexIndex);
                            facetCenter += vertices[vertexIndex];
                        }
                    }
                    // A support plane contains the three vertices that define it.
                    facetCenter /= static_cast<Real>(facetVertexIndices.size());
                    if (dot(normal, facetCenter) < 0)
                    {
                        normal = -normal;
                    }

                    // A vertex of a regular facet differs from the facet center.
                    const Vec3 tangent = normalizedOrZero(vertices[facetVertexIndices.front()] - facetCenter);
                    const Vec3 bitangent = cross(normal, tangent);
                    std::sort(
                        facetVertexIndices.begin(), facetVertexIndices.end(),
                        [&](int firstIndex, int secondIndex)
                        {
                            const Vec3 firstOffset = vertices[firstIndex] - facetCenter;
                            const Vec3 secondOffset = vertices[secondIndex] - facetCenter;
                            return std::atan2(dot(firstOffset, bitangent), dot(firstOffset, tangent)) <
                                   std::atan2(dot(secondOffset, bitangent), dot(secondOffset, tangent));
                        });

                    for (std::size_t vertex = 1; vertex + 1 < facetVertexIndices.size(); ++vertex)
                    {
                        appendTriangle(
                            triangles, facetVertexIndices.front(), facetVertexIndices[vertex],
                            facetVertexIndices[vertex + 1]);
                    }
                }
            }
        }
        return triangles;
    }

    RegularPolygonPrism::RegularPolygonPrism() noexcept = default;

    RegularPolygonPrism::RegularPolygonPrism(Real circumradius, Real height, int sideCount)
    {
        setParameter(circumradius, height, sideCount);
    }

    void RegularPolygonPrism::setParameter(Real circumradius, Real height, int sideCount)
    {
        setRegularPrism(circumradius, height, sideCount);
    }

    Tetrahedron::Tetrahedron() noexcept = default;

    Tetrahedron::Tetrahedron(Real circumradius)
    {
        setParameter(circumradius);
    }

    void Tetrahedron::setParameter(Real circumradius)
    {
        setRegularPolyhedron({{1, 1, 1}, {-1, -1, 1}, {-1, 1, -1}, {1, -1, -1}}, circumradius);
    }

    Dodecahedron::Dodecahedron() noexcept = default;

    Dodecahedron::Dodecahedron(Real circumradius)
    {
        setParameter(circumradius);
    }

    void Dodecahedron::setParameter(Real circumradius)
    {
        const Real goldenRatio = 0.5 * (1 + std::sqrt(5.0));
        // The golden ratio is positive.
        const Real inverseGoldenRatio = 1 / goldenRatio;
        constexpr Real k_signs[] = {-1, 1};
        std::vector<Vec3> vertices;
        vertices.reserve(20);
        for (Real xSign : k_signs)
        {
            for (Real ySign : k_signs)
            {
                for (Real zSign : k_signs)
                {
                    vertices.emplace_back(xSign, ySign, zSign);
                }
            }
        }
        for (Real firstSign : k_signs)
        {
            for (Real secondSign : k_signs)
            {
                vertices.emplace_back(0, firstSign * inverseGoldenRatio, secondSign * goldenRatio);
                vertices.emplace_back(firstSign * inverseGoldenRatio, secondSign * goldenRatio, 0);
                vertices.emplace_back(firstSign * goldenRatio, 0, secondSign * inverseGoldenRatio);
            }
        }
        setRegularPolyhedron(std::move(vertices), circumradius);
    }

    Icosahedron::Icosahedron() noexcept = default;

    Icosahedron::Icosahedron(Real circumradius)
    {
        setParameter(circumradius);
    }

    void Icosahedron::setParameter(Real circumradius)
    {
        const Real goldenRatio = 0.5 * (1 + std::sqrt(5.0));
        constexpr Real k_signs[] = {-1, 1};
        std::vector<Vec3> vertices;
        vertices.reserve(12);
        for (Real firstSign : k_signs)
        {
            for (Real secondSign : k_signs)
            {
                vertices.emplace_back(0, firstSign, secondSign * goldenRatio);
                vertices.emplace_back(firstSign, secondSign * goldenRatio, 0);
                vertices.emplace_back(firstSign * goldenRatio, 0, secondSign);
            }
        }
        setRegularPolyhedron(std::move(vertices), circumradius);
    }

    HexagonalPrism::HexagonalPrism() noexcept = default;

    HexagonalPrism::HexagonalPrism(Real circumradius, Real height)
    {
        setParameter(circumradius, height);
    }

    void HexagonalPrism::setParameter(Real circumradius, Real height)
    {
        setRegularPrism(circumradius, height, 6);
    }

    TriangularPrism::TriangularPrism() noexcept = default;

    TriangularPrism::TriangularPrism(Real circumradius, Real height)
    {
        setParameter(circumradius, height);
    }

    void TriangularPrism::setParameter(Real circumradius, Real height)
    {
        setRegularPrism(circumradius, height, 3);
    }

    Octahedron::Octahedron() noexcept = default;

    Octahedron::Octahedron(const Vec3& halfLengths)
    {
        setParameter(halfLengths);
    }

    void Octahedron::setParameter(const Vec3& halfLengths)
    {
        if (!(halfLengths.x > 0 && halfLengths.y > 0 && halfLengths.z > 0) || !std::isfinite(halfLengths.x) ||
            !std::isfinite(halfLengths.y) || !std::isfinite(halfLengths.z))
        {
            throw std::invalid_argument("Octahedron half-lengths must be positive and finite.");
        }

        std::vector<Vec3> vertices = {{halfLengths.x, 0, 0},  {-halfLengths.x, 0, 0}, {0, halfLengths.y, 0},
                                      {0, -halfLengths.y, 0}, {0, 0, halfLengths.z},  {0, 0, -halfLengths.z}};
        std::vector<SurfaceTriangle> triangles;
        triangles.reserve(8);
        appendTriangle(triangles, 0, 2, 4);
        appendTriangle(triangles, 2, 1, 4);
        appendTriangle(triangles, 1, 3, 4);
        appendTriangle(triangles, 3, 0, 4);
        appendTriangle(triangles, 2, 0, 5);
        appendTriangle(triangles, 1, 2, 5);
        appendTriangle(triangles, 3, 1, 5);
        appendTriangle(triangles, 0, 3, 5);
        setPolyhedron(std::move(vertices), std::move(triangles));
    }

    Pyramid::Pyramid() noexcept = default;

    Pyramid::Pyramid(Real baseSizeX, Real baseSizeY, Real height)
    {
        setParameter(baseSizeX, baseSizeY, height);
    }

    void Pyramid::setParameter(Real baseSizeX, Real baseSizeY, Real height)
    {
        if (!(baseSizeX > 0 && baseSizeY > 0 && height > 0) || !std::isfinite(baseSizeX) || !std::isfinite(baseSizeY) ||
            !std::isfinite(height))
        {
            throw std::invalid_argument("Pyramid base sizes and height must be positive and finite.");
        }

        const Real halfBaseX = 0.5 * baseSizeX;
        const Real halfBaseY = 0.5 * baseSizeY;
        const Real halfHeight = 0.5 * height;
        std::vector<Vec3> vertices = {
            {-halfBaseX, -halfBaseY, -halfHeight},
            {halfBaseX, -halfBaseY, -halfHeight},
            {halfBaseX, halfBaseY, -halfHeight},
            {-halfBaseX, halfBaseY, -halfHeight},
            {0, 0, halfHeight}
        };
        std::vector<SurfaceTriangle> triangles;
        triangles.reserve(6);
        appendTriangle(triangles, 0, 2, 1);
        appendTriangle(triangles, 0, 3, 2);
        appendTriangle(triangles, 0, 1, 4);
        appendTriangle(triangles, 1, 2, 4);
        appendTriangle(triangles, 2, 3, 4);
        appendTriangle(triangles, 3, 0, 4);
        setPolyhedron(std::move(vertices), std::move(triangles));
    }

    namespace
    {
        /// Maximum face count for a single generated curved surface.
        constexpr std::size_t k_maxCurvedSurfaceTriangles = 2'000'000;
        /// Maximum vertex count for a single generated curved surface.
        constexpr std::size_t k_maxCurvedSurfaceNodes = 1'000'002;

        /// Tests dimensions and spacings that must be strictly positive.
        bool isFiniteAndPositive(Real value) noexcept
        {
            return isFinite(value) && value > 0;
        }

        /// Eight refinements of the twenty-face seed fit within the curved-surface budget.
        constexpr int k_maxCurvedSurfaceSubdivisions = 8;

        /// Selects an icosahedron refinement from the surface size and SDF grid spacing.
        int computeIcosphereSubdivisionCount(Real radius, Real sdfGridSpacing)
        {
            Real edgeLength = 2 * radius;
            int subdivisions = 0;
            while (edgeLength > sdfGridSpacing)
            {
                edgeLength *= 0.5;
                ++subdivisions;
                if (subdivisions > k_maxCurvedSurfaceSubdivisions)
                {
                    throw std::length_error("Curved surface spacing exceeds the supported mesh size.");
                }
            }
            return subdivisions;
        }

        /// Builds a welded unit icosphere, projecting newly added vertices after each refinement.
        void
        buildUnitIcosphere(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, int subdivisions)
        {
            buildIcosahedron(positions, triangles);
            for (int subdivisionIndex = 0; subdivisionIndex < subdivisions; ++subdivisionIndex)
            {
                const std::size_t previousCount = positions.size();
                subdivideSurface(positions, triangles);
                for (std::size_t vertexIndex = previousCount; vertexIndex < positions.size(); ++vertexIndex)
                {
                    positions[vertexIndex] = normalizedOrZero(positions[vertexIndex], 0);
                }
            }
        }

        /// Projects a unit source-frame direction onto the superellipsoid surface along its radius.
        Vec3 projectRadiallyToSuperellipsoidSurface(
            const Vec3& direction, const Vec3& semiAxes, Real equatorialExponent, Real polarExponent) noexcept
        {
            const Real negativeInfinity = -std::numeric_limits<Real>::infinity();
            const auto logPower = [negativeInfinity](Real value, Real power)
            {
                return value > 0 ? power * std::log(value) : negativeInfinity;
            };
            const auto logAdd = [negativeInfinity](Real first, Real second)
            {
                if (first == negativeInfinity)
                {
                    return second;
                }
                if (second == negativeInfinity)
                {
                    return first;
                }
                const Real larger = std::max(first, second);
                return larger + std::log(std::exp(first - larger) + std::exp(second - larger));
            };
            // The semi-axes and exponents are positive, as ensured by setParameter().
            const Real equatorialPower = 2 / equatorialExponent;
            const Real polarPower = 2 / polarExponent;
            const Real logEquatorialMeasure = logAdd(
                logPower(std::abs(direction.x / semiAxes.x), equatorialPower),
                logPower(std::abs(direction.y / semiAxes.y), equatorialPower));
            const Real logEquatorialBlock = logEquatorialMeasure == negativeInfinity
                                                ? negativeInfinity
                                                : (equatorialExponent / polarExponent) * logEquatorialMeasure;
            const Real logMeasure =
                logAdd(logEquatorialBlock, logPower(std::abs(direction.z / semiAxes.z), polarPower));
            return std::exp(-0.5 * polarExponent * logMeasure) * direction;
        }

        /// Converts a source arc or straight length [m] to a supported segment count.
        int computeSurfaceSegmentCount(Real length, Real surfaceSpacing, int minimumSegments)
        {
            if (!isFiniteAndPositive(surfaceSpacing))
            {
                throw std::invalid_argument("Surface spacing must be positive and finite.");
            }
            const Real requestedSegmentCount = std::ceil(length / surfaceSpacing);
            if (!isFinite(requestedSegmentCount) || requestedSegmentCount > static_cast<Real>(k_maxCurvedSurfaceNodes))
            {
                throw std::length_error("Curved surface spacing exceeds the supported mesh size.");
            }
            return std::max(minimumSegments, static_cast<int>(requestedSegmentCount));
        }

        /// Checks the curved surface mesh limits before reserving node and triangle storage.
        void reserveCurvedSurface(
            std::vector<Vec3>& positions,
            std::vector<SurfaceTriangle>& triangles,
            std::size_t surfaceNodeCount,
            std::size_t faceCount)
        {
            if (surfaceNodeCount > k_maxCurvedSurfaceNodes || faceCount > k_maxCurvedSurfaceTriangles)
            {
                throw std::length_error("Curved surface spacing exceeds the supported mesh size.");
            }
            positions.reserve(surfaceNodeCount);
            triangles.reserve(faceCount);
        }

        /// Appends the distinct vertices of one latitude or disk-cap ring in increasing azimuth.
        void appendLatitudeRing(std::vector<Vec3>& positions, Real radius, Real z, int segments)
        {
            for (int segment = 0; segment < segments; ++segment)
            {
                const Real angle = k_twoPi * segment / segments;
                positions.push_back({radius * std::cos(angle), radius * std::sin(angle), z});
            }
        }

        /// Joins successive rings and the two pole vertices with outward winding.
        void appendCappedRingSurfaceTriangles(std::vector<SurfaceTriangle>& triangles, int rings, int segments)
        {
            const int finalRing = 1 + (rings - 1) * segments;
            const int finalPole = finalRing + segments;
            for (int segment = 0; segment < segments; ++segment)
            {
                const int next = (segment + 1) % segments;
                appendTriangle(triangles, 0, 1 + next, 1 + segment);
                appendTriangle(triangles, finalPole, finalRing + segment, finalRing + next);
            }
            for (int ring = 0; ring + 1 < rings; ++ring)
            {
                const int first = 1 + ring * segments;
                const int second = first + segments;
                for (int segment = 0; segment < segments; ++segment)
                {
                    const int next = (segment + 1) % segments;
                    appendTriangle(triangles, first + segment, first + next, second + next);
                    appendTriangle(triangles, first + segment, second + next, second + segment);
                }
            }
        }

        /// Appends a tube ring in the plane spanned by the supplied unit radial direction and the z axis.
        void appendTubeRing(
            std::vector<Vec3>& positions, const Vec3& center, const Vec3& radial, Real radius, int segments)
        {
            for (int segment = 0; segment < segments; ++segment)
            {
                const Real angle = k_twoPi * segment / segments;
                positions.push_back(center + radius * (std::cos(angle) * radial + std::sin(angle) * Vec3::unitZ()));
            }
        }

        /// Joins periodic tube rings without duplicating vertices along either seam.
        void appendClosedTubeSurfaceTriangles(std::vector<SurfaceTriangle>& triangles, int rings, int segments)
        {
            for (int ring = 0; ring < rings; ++ring)
            {
                const int first = ring * segments;
                const int second = ((ring + 1) % rings) * segments;
                for (int segment = 0; segment < segments; ++segment)
                {
                    const int next = (segment + 1) % segments;
                    appendTriangle(triangles, first + segment, second + segment, second + next);
                    appendTriangle(triangles, first + segment, second + next, first + next);
                }
            }
        }
    } // namespace

    Sphere::Sphere() noexcept = default;

    Sphere::Sphere(Real radius)
    {
        setParameter(radius);
    }

    void Sphere::setParameter(Real radius)
    {
        if (!isFiniteAndPositive(radius))
        {
            throw std::invalid_argument("Sphere radius must be positive and finite.");
        }
        radius_ = radius;
        clearBuiltGeometry();
    }

    Real Sphere::radius() const noexcept
    {
        return radius_;
    }

    void Sphere::setSurfaceSubdivisionCount(int subdivisionCount)
    {
        if (subdivisionCount < 0 || subdivisionCount > k_maxCurvedSurfaceSubdivisions)
        {
            throw std::invalid_argument("Surface subdivision count must be between zero and eight.");
        }
        surfaceSubdivisionCount_ = subdivisionCount;
        clearBuiltGeometry();
    }

    void Sphere::samplingBounds(Vec3& minimum, Vec3& maximum) const
    {
        if (radius_ == 0)
        {
            throw std::logic_error("Set a sphere radius before generating geometry.");
        }
        minimum = Vec3(-radius_);
        maximum = Vec3(radius_);
    }

    Real Sphere::evaluateSignedDistance(const Vec3& position) const
    {
        return norm(position) - radius_;
    }

    void Sphere::sampleSurface(std::vector<Vec3>& positions,
                               std::vector<SurfaceTriangle>& triangles,
                               Real sdfGridSpacing) const
    {
        const int subdivisions = surfaceSubdivisionCount_ >= 0
                                     ? surfaceSubdivisionCount_
                                     : computeIcosphereSubdivisionCount(radius_, sdfGridSpacing);
        buildUnitIcosphere(positions, triangles, subdivisions);
        for (Vec3& position : positions)
        {
            position *= radius_;
        }
    }

    Superellipsoid::Superellipsoid() noexcept = default;

    Superellipsoid::Superellipsoid(
        Real semiAxisX, Real semiAxisY, Real semiAxisZ, Real equatorialExponent, Real polarExponent)
    {
        setParameter(semiAxisX, semiAxisY, semiAxisZ, equatorialExponent, polarExponent);
    }

    void Superellipsoid::setParameter(
        Real semiAxisX, Real semiAxisY, Real semiAxisZ, Real equatorialExponent, Real polarExponent)
    {
        if (!isFiniteAndPositive(semiAxisX) || !isFiniteAndPositive(semiAxisY) || !isFiniteAndPositive(semiAxisZ) ||
            !isFiniteAndPositive(equatorialExponent) || !isFiniteAndPositive(polarExponent))
        {
            throw std::invalid_argument("Superellipsoid radii and exponents must be positive and finite.");
        }
        semiAxes_ = {semiAxisX, semiAxisY, semiAxisZ};
        equatorialExponent_ = equatorialExponent;
        polarExponent_ = polarExponent;
        clearBuiltGeometry();
    }

    void Superellipsoid::setSurfaceSubdivisionCount(int subdivisionCount)
    {
        if (subdivisionCount < 0 || subdivisionCount > k_maxCurvedSurfaceSubdivisions)
        {
            throw std::invalid_argument("Surface subdivision count must be between zero and eight.");
        }
        surfaceSubdivisionCount_ = subdivisionCount;
        clearBuiltGeometry();
    }

    void Superellipsoid::samplingBounds(Vec3& minimum, Vec3& maximum) const
    {
        if (equatorialExponent_ == 0)
        {
            throw std::logic_error("Set the superellipsoid dimensions before generating geometry.");
        }
        minimum = -semiAxes_;
        maximum = semiAxes_;
    }

    Vec3 Superellipsoid::evaluateImplicitSurfaceGradient(const Vec3& position) const noexcept
    {
        const Real x = std::abs(position.x / semiAxes_.x);
        const Real y = std::abs(position.y / semiAxes_.y);
        const Real z = std::abs(position.z / semiAxes_.z);
        // The semi-axes and exponents are positive, as ensured by setParameter().
        const Real equatorialPower = 2 / equatorialExponent_;
        const Real polarPower = 2 / polarExponent_;
        const Real equatorialMeasure = std::pow(x, equatorialPower) + std::pow(y, equatorialPower);
        Vec3 gradient;
        if (equatorialMeasure > 0)
        {
            const Real factor = polarPower * std::pow(equatorialMeasure, equatorialExponent_ / polarExponent_ - 1);
            if (x > 0)
            {
                gradient.x = std::copysign(factor * std::pow(x, equatorialPower - 1) / semiAxes_.x, position.x);
            }
            if (y > 0)
            {
                gradient.y = std::copysign(factor * std::pow(y, equatorialPower - 1) / semiAxes_.y, position.y);
            }
        }
        if (z > 0)
        {
            gradient.z = std::copysign(polarPower * std::pow(z, polarPower - 1) / semiAxes_.z, position.z);
        }
        return gradient;
    }

    Real Superellipsoid::evaluateSignedDistance(const Vec3& position) const
    {
        const Real pointRadius = norm(position);
        if (pointRadius == 0)
        {
            return -std::min({semiAxes_.x, semiAxes_.y, semiAxes_.z});
        }
        const Vec3 direction = position / pointRadius;
        const Vec3 surfacePoint =
            projectRadiallyToSuperellipsoidSurface(direction, semiAxes_, equatorialExponent_, polarExponent_);
        const Real radialDistance = pointRadius - norm(surfacePoint);
        const Vec3 normal = normalizedOrZero(evaluateImplicitSurfaceGradient(surfacePoint));
        if (normal == Vec3::zero())
        {
            return radialDistance;
        }
        return radialDistance * std::min(Real{1}, std::abs(dot(direction, normal)));
    }

    void Superellipsoid::sampleSurface(
        std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing) const
    {
        const int subdivisions = surfaceSubdivisionCount_ >= 0
                                     ? surfaceSubdivisionCount_
                                     : computeIcosphereSubdivisionCount(norm(semiAxes_), sdfGridSpacing);
        buildIcosahedron(positions, triangles);
        const auto projectRange = [&](std::size_t first)
        {
            for (std::size_t vertexIndex = first; vertexIndex < positions.size(); ++vertexIndex)
            {
                const Vec3 direction = normalizedOrZero(positions[vertexIndex], 0);
                positions[vertexIndex] =
                    projectRadiallyToSuperellipsoidSurface(direction, semiAxes_, equatorialExponent_, polarExponent_);
            }
        };
        projectRange(0);
        for (int subdivisionIndex = 0; subdivisionIndex < subdivisions; ++subdivisionIndex)
        {
            const std::size_t previousCount = positions.size();
            subdivideSurface(positions, triangles);
            projectRange(previousCount);
        }
    }

    CutSphere::CutSphere() noexcept = default;

    CutSphere::CutSphere(Real radius, Real cutPlaneZ)
    {
        setParameter(radius, cutPlaneZ);
    }

    void CutSphere::setParameter(Real radius, Real cutPlaneZ)
    {
        if (!isFiniteAndPositive(radius) || !isFinite(cutPlaneZ) || cutPlaneZ <= -radius || cutPlaneZ >= radius)
        {
            throw std::invalid_argument("A cut sphere requires a positive radius and an interior cut height.");
        }
        // The positive radius is checked above.
        const Real relativeCutHeight = cutPlaneZ / radius;
        radius_ = radius;
        cutPlaneZ_ = cutPlaneZ;
        cutRimRadius_ = radius * std::sqrt((1 - relativeCutHeight) * (1 + relativeCutHeight));
        clearBuiltGeometry();
    }

    void CutSphere::setTargetSurfaceSpacing(Real targetSurfaceSpacing)
    {
        if (!isFiniteAndPositive(targetSurfaceSpacing))
        {
            throw std::invalid_argument("Cut sphere surface spacing must be finite and positive.");
        }
        targetSurfaceSpacing_ = targetSurfaceSpacing;
        clearBuiltGeometry();
    }

    void CutSphere::samplingBounds(Vec3& minimum, Vec3& maximum) const
    {
        if (radius_ == 0)
        {
            throw std::logic_error("Set a cut sphere radius and cut height before generating geometry.");
        }
        const Real radialExtent = cutPlaneZ_ >= 0 ? radius_ : cutRimRadius_;
        minimum = {-radialExtent, -radialExtent, -radius_};
        maximum = {radialExtent, radialExtent, cutPlaneZ_};
    }

    Real CutSphere::evaluateSignedDistance(const Vec3& position) const
    {
        const Real radialDistance = std::hypot(position.x, position.y);
        const Real centerDistance = std::hypot(radialDistance, position.z);
        const Real rimDistance = std::hypot(radialDistance - cutRimRadius_, position.z - cutPlaneZ_);
        const Real capDistance = std::hypot(std::max(radialDistance - cutRimRadius_, Real{0}), position.z - cutPlaneZ_);
        // At the center, any retained point of the sphere is at the same distance.
        const bool projectionOnShell = centerDistance == 0 || radius_ * (position.z / centerDistance) <= cutPlaneZ_;
        const Real shellDistance = projectionOnShell ? std::abs(centerDistance - radius_) : rimDistance;
        const Real surfaceDistance = std::min(shellDistance, capDistance);
        return centerDistance <= radius_ && position.z <= cutPlaneZ_ ? -surfaceDistance : surfaceDistance;
    }

    void CutSphere::sampleSurface(
        std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing) const
    {
        const Real edgeSpacing = 0.5 * (targetSurfaceSpacing_ > 0 ? targetSurfaceSpacing_ : sdfGridSpacing);
        const Real radialExtent = cutPlaneZ_ >= 0 ? radius_ : cutRimRadius_;
        // Sampling bounds have already checked the radius.
        const Real polarAngle = std::acos(-cutPlaneZ_ / radius_);
        const int circumferentialSegments = computeSurfaceSegmentCount(k_twoPi * radialExtent, edgeSpacing, 8);
        const int shellSegments = computeSurfaceSegmentCount(radius_ * polarAngle, edgeSpacing, 2);
        const int capSegments = computeSurfaceSegmentCount(cutRimRadius_, edgeSpacing, 1);
        const int ringCount = shellSegments + capSegments - 1;
        const auto ringNodeCount = static_cast<std::size_t>(ringCount) * circumferentialSegments;
        reserveCurvedSurface(positions, triangles, ringNodeCount + 2, 2 * ringNodeCount);
        positions.emplace_back(0, 0, -radius_);
        // Segment counts are positive, including the two minimum shell segments.
        for (int ringIndex = 1; ringIndex < shellSegments; ++ringIndex)
        {
            const Real angle = polarAngle * ringIndex / shellSegments;
            appendLatitudeRing(
                positions, radius_ * std::sin(angle), -radius_ * std::cos(angle), circumferentialSegments);
        }
        appendLatitudeRing(positions, cutRimRadius_, cutPlaneZ_, circumferentialSegments);
        for (int ringIndex = 1; ringIndex < capSegments; ++ringIndex)
        {
            const Real ringRadius = cutRimRadius_ * (1 - static_cast<Real>(ringIndex) / capSegments);
            appendLatitudeRing(positions, ringRadius, cutPlaneZ_, circumferentialSegments);
        }
        positions.emplace_back(0, 0, cutPlaneZ_);
        appendCappedRingSurfaceTriangles(triangles, ringCount, circumferentialSegments);
    }

    Link::Link() noexcept = default;

    Link::Link(Real centerlineBendRadius, Real tubeRadius, Real straightSectionLength)
    {
        setParameter(centerlineBendRadius, tubeRadius, straightSectionLength);
    }

    void Link::setParameter(Real centerlineBendRadius, Real tubeRadius, Real straightSectionLength)
    {
        if (!isFiniteAndPositive(centerlineBendRadius) || !isFiniteAndPositive(tubeRadius) ||
            tubeRadius >= centerlineBendRadius || !isFiniteNonnegative(straightSectionLength) ||
            !isFinite(centerlineBendRadius + tubeRadius + 0.5 * straightSectionLength))
        {
            throw std::invalid_argument("A link requires a bend radius larger than its positive tube radius "
                                        "and a nonnegative straight length.");
        }
        centerlineBendRadius_ = centerlineBendRadius;
        straightSectionLength_ = straightSectionLength;
        tubeRadius_ = tubeRadius;
        clearBuiltGeometry();
    }

    void Link::setTargetSurfaceSpacing(Real targetSurfaceSpacing)
    {
        if (!isFiniteAndPositive(targetSurfaceSpacing))
        {
            throw std::invalid_argument("Link surface spacing must be finite and positive.");
        }
        targetSurfaceSpacing_ = targetSurfaceSpacing;
        clearBuiltGeometry();
    }

    void Link::samplingBounds(Vec3& minimum, Vec3& maximum) const
    {
        if (tubeRadius_ == 0)
        {
            throw std::logic_error("Set the link dimensions before generating geometry.");
        }
        const Real radialExtent = centerlineBendRadius_ + tubeRadius_;
        maximum = {radialExtent, radialExtent + 0.5 * straightSectionLength_, tubeRadius_};
        minimum = -maximum;
    }

    Real Link::evaluateSignedDistance(const Vec3& position) const
    {
        const Real bendAxialDistance = std::max(std::abs(position.y) - 0.5 * straightSectionLength_, Real{0});
        return std::hypot(std::hypot(position.x, bendAxialDistance) - centerlineBendRadius_, position.z) - tubeRadius_;
    }

    void Link::sampleSurface(std::vector<Vec3>& positions,
                             std::vector<SurfaceTriangle>& triangles,
                             Real sdfGridSpacing) const
    {
        const Real edgeSpacing = 0.5 * (targetSurfaceSpacing_ > 0 ? targetSurfaceSpacing_ : sdfGridSpacing);
        const Real halfStraightLength = 0.5 * straightSectionLength_;
        const int bendSegments =
            computeSurfaceSegmentCount(k_pi * (centerlineBendRadius_ + tubeRadius_), edgeSpacing, 6);
        const int straightSegments =
            straightSectionLength_ > 0 ? computeSurfaceSegmentCount(straightSectionLength_, edgeSpacing, 1) : 0;
        const int tubeSegments = computeSurfaceSegmentCount(k_twoPi * tubeRadius_, edgeSpacing, 8);
        const int ringCount = 2 * (bendSegments + straightSegments);
        const auto surfaceNodeCount = static_cast<std::size_t>(ringCount) * tubeSegments;
        reserveCurvedSurface(positions, triangles, surfaceNodeCount, 2 * surfaceNodeCount);
        for (int sideIndex = 0; sideIndex < 2; ++sideIndex)
        {
            const Real sideSign = sideIndex == 0 ? 1 : -1;
            const Vec3 straightRadial{sideSign, 0, 0};
            // The loop runs only if the straight section has a nonzero segment count.
            for (int ringIndex = 0; ringIndex < straightSegments; ++ringIndex)
            {
                const Real axialPosition = -halfStraightLength + straightSectionLength_ * ringIndex / straightSegments;
                const Vec3 center{sideSign * centerlineBendRadius_, sideSign * axialPosition, 0};
                appendTubeRing(positions, center, straightRadial, tubeRadius_, tubeSegments);
            }
            const Vec3 bendCenter{0, sideSign * halfStraightLength, 0};
            // Each bend has at least six segments.
            for (int ringIndex = 0; ringIndex < bendSegments; ++ringIndex)
            {
                const Real angle = k_pi * ringIndex / bendSegments;
                const Vec3 radial{sideSign * std::cos(angle), sideSign * std::sin(angle), 0};
                appendTubeRing(
                    positions, bendCenter + centerlineBendRadius_ * radial, radial, tubeRadius_, tubeSegments);
            }
        }
        appendClosedTubeSurfaceTriangles(triangles, ringCount, tubeSegments);
    }

    Torus::Torus() noexcept = default;

    Torus::Torus(Real majorRadius, Real tubeRadius)
    {
        setParameter(majorRadius, tubeRadius);
    }

    void Torus::setParameter(Real majorRadius, Real tubeRadius)
    {
        if (!isFiniteAndPositive(majorRadius) || !isFiniteAndPositive(tubeRadius) || tubeRadius >= majorRadius ||
            !isFinite(majorRadius + tubeRadius))
        {
            throw std::invalid_argument("A torus requires a major radius larger than its positive tube radius.");
        }
        majorRadius_ = majorRadius;
        tubeRadius_ = tubeRadius;
        clearBuiltGeometry();
    }

    void Torus::setTargetSurfaceSpacing(Real targetSurfaceSpacing)
    {
        if (!isFiniteAndPositive(targetSurfaceSpacing))
        {
            throw std::invalid_argument("Torus surface spacing must be finite and positive.");
        }
        targetSurfaceSpacing_ = targetSurfaceSpacing;
        clearBuiltGeometry();
    }

    void Torus::samplingBounds(Vec3& minimum, Vec3& maximum) const
    {
        if (tubeRadius_ == 0)
        {
            throw std::logic_error("Set both torus radii before generating geometry.");
        }
        const Real radialExtent = majorRadius_ + tubeRadius_;
        maximum = {radialExtent, radialExtent, tubeRadius_};
        minimum = -maximum;
    }

    Real Torus::evaluateSignedDistance(const Vec3& position) const
    {
        return std::hypot(std::hypot(position.x, position.y) - majorRadius_, position.z) - tubeRadius_;
    }

    void Torus::sampleSurface(std::vector<Vec3>& positions,
                              std::vector<SurfaceTriangle>& triangles,
                              Real sdfGridSpacing) const
    {
        const Real edgeSpacing = 0.5 * (targetSurfaceSpacing_ > 0 ? targetSurfaceSpacing_ : sdfGridSpacing);
        const int ringCount = computeSurfaceSegmentCount(k_twoPi * (majorRadius_ + tubeRadius_), edgeSpacing, 12);
        const int tubeSegments = computeSurfaceSegmentCount(k_twoPi * tubeRadius_, edgeSpacing, 8);
        const auto surfaceNodeCount = static_cast<std::size_t>(ringCount) * tubeSegments;
        reserveCurvedSurface(positions, triangles, surfaceNodeCount, 2 * surfaceNodeCount);
        // The ring count has a positive lower bound.
        for (int ringIndex = 0; ringIndex < ringCount; ++ringIndex)
        {
            const Real angle = k_twoPi * ringIndex / ringCount;
            const Vec3 radial{std::cos(angle), std::sin(angle), 0};
            appendTubeRing(positions, majorRadius_ * radial, radial, tubeRadius_, tubeSegments);
        }
        appendClosedTubeSurfaceTriangles(triangles, ringCount, tubeSegments);
    }

    Capsule::Capsule() noexcept = default;

    Capsule::Capsule(Real radius, Real cylinderLength)
    {
        setParameter(radius, cylinderLength);
    }

    void Capsule::setParameter(Real radius, Real cylinderLength)
    {
        if (!isFiniteAndPositive(radius) || !isFiniteNonnegative(cylinderLength) ||
            !isFinite(radius + 0.5 * cylinderLength))
        {
            throw std::invalid_argument("A capsule requires a positive radius and a nonnegative cylinder length.");
        }
        radius_ = radius;
        cylinderLength_ = cylinderLength;
        clearBuiltGeometry();
    }

    void Capsule::setTargetSurfaceSpacing(Real targetSurfaceSpacing)
    {
        if (!isFiniteAndPositive(targetSurfaceSpacing))
        {
            throw std::invalid_argument("Capsule surface spacing must be finite and positive.");
        }
        targetSurfaceSpacing_ = targetSurfaceSpacing;
        clearBuiltGeometry();
    }

    void Capsule::samplingBounds(Vec3& minimum, Vec3& maximum) const
    {
        if (radius_ == 0)
        {
            throw std::logic_error("Set the capsule dimensions before generating geometry.");
        }
        maximum = {radius_, radius_, radius_ + 0.5 * cylinderLength_};
        minimum = -maximum;
    }

    Real Capsule::evaluateSignedDistance(const Vec3& position) const
    {
        const Real halfCylinderLength = 0.5 * cylinderLength_;
        const Real axialDistance = position.z - std::clamp(position.z, -halfCylinderLength, halfCylinderLength);
        return std::hypot(position.x, position.y, axialDistance) - radius_;
    }

    void Capsule::sampleSurface(std::vector<Vec3>& positions,
                                std::vector<SurfaceTriangle>& triangles,
                                Real sdfGridSpacing) const
    {
        const Real edgeSpacing = 0.5 * (targetSurfaceSpacing_ > 0 ? targetSurfaceSpacing_ : sdfGridSpacing);
        const Real halfCylinderLength = 0.5 * cylinderLength_;
        const int circumferentialSegments = computeSurfaceSegmentCount(k_twoPi * radius_, edgeSpacing, 8);
        const int capSegments = computeSurfaceSegmentCount(k_halfPi * radius_, edgeSpacing, 2);
        const int cylinderSegments =
            cylinderLength_ > 0 ? computeSurfaceSegmentCount(cylinderLength_, edgeSpacing, 1) : 0;
        const int ringCount = 2 * capSegments + cylinderSegments - 1;
        const auto ringNodeCount = static_cast<std::size_t>(ringCount) * circumferentialSegments;
        reserveCurvedSurface(positions, triangles, ringNodeCount + 2, 2 * ringNodeCount);
        positions.emplace_back(0, 0, -halfCylinderLength - radius_);
        // Each hemispherical cap has at least two segments.
        for (int ringIndex = 1; ringIndex < capSegments; ++ringIndex)
        {
            const Real angle = k_halfPi * ringIndex / capSegments;
            appendLatitudeRing(
                positions, radius_ * std::sin(angle), -halfCylinderLength - radius_ * std::cos(angle),
                circumferentialSegments);
        }
        appendLatitudeRing(positions, radius_, -halfCylinderLength, circumferentialSegments);
        // A zero-length cylinder has one shared equator, so this loop is skipped.
        for (int ringIndex = 1; ringIndex <= cylinderSegments; ++ringIndex)
        {
            const Real height = -halfCylinderLength + cylinderLength_ * ringIndex / cylinderSegments;
            appendLatitudeRing(positions, radius_, height, circumferentialSegments);
        }
        for (int ringIndex = 1; ringIndex < capSegments; ++ringIndex)
        {
            const Real angle = k_halfPi * ringIndex / capSegments;
            appendLatitudeRing(
                positions, radius_ * std::cos(angle), halfCylinderLength + radius_ * std::sin(angle),
                circumferentialSegments);
        }
        positions.emplace_back(0, 0, halfCylinderLength + radius_);
        appendCappedRingSurfaceTriangles(triangles, ringCount, circumferentialSegments);
    }

    namespace
    {
        /// Builds a welded reference surface and applies a seeded, smooth radial height field.
        std::unique_ptr<TriangleMesh> buildRadiallyPerturbedMesh(
            const Vec3& semiAxes,
            Real equatorialExponent,
            Real polarExponent,
            Real minimumRadialOffset,
            Real maximumRadialOffset,
            int subdivisionLevel,
            std::uint64_t seed)
        {
            if (!isFinite(semiAxes) || semiAxes.x <= 0 || semiAxes.y <= 0 || semiAxes.z <= 0 ||
                !isFinite(equatorialExponent) || equatorialExponent <= 0 || !isFinite(polarExponent) ||
                polarExponent <= 0)
            {
                throw std::invalid_argument("Random mesh needs positive finite semi-axes and shape exponents.");
            }
            if (!isFinite(minimumRadialOffset) || !isFinite(maximumRadialOffset) ||
                minimumRadialOffset > maximumRadialOffset || subdivisionLevel < 0)
            {
                throw std::invalid_argument("Random mesh needs ordered finite heights and nonnegative subdivision.");
            }
            int triangleCount = 20;
            for (int subdivisionIndex = 0; subdivisionIndex < subdivisionLevel; ++subdivisionIndex)
            {
                if (triangleCount > std::numeric_limits<int>::max() / 4)
                {
                    throw std::length_error("Random mesh subdivision exceeds the int index range.");
                }
                triangleCount *= 4;
            }

            std::vector<Vec3> positions;
            std::vector<SurfaceTriangle> triangles;
            buildIcosahedron(positions, triangles);
            for (auto& position : positions)
            {
                position =
                    projectRadiallyToSuperellipsoidSurface(position, semiAxes, equatorialExponent, polarExponent);
            }
            for (int subdivisionIndex = 0; subdivisionIndex < subdivisionLevel; ++subdivisionIndex)
            {
                const std::size_t midpointBegin = positions.size();
                subdivideSurface(positions, triangles);
                for (std::size_t vertexIndex = midpointBegin; vertexIndex < positions.size(); ++vertexIndex)
                {
                    const Vec3 direction = normalizedOrZero(positions[vertexIndex], 0);
                    positions[vertexIndex] =
                        projectRadiallyToSuperellipsoidSurface(direction, semiAxes, equatorialExponent, polarExponent);
                }
            }

            std::vector<Vec3> directions;
            directions.reserve(positions.size());
            for (const auto& position : positions)
            {
                const Real radius = norm(position);
                if (!isFinite(radius) || radius <= 0)
                {
                    throw std::invalid_argument("Random mesh reference surface needs positive finite radii.");
                }
                directions.push_back(position / radius);
            }
            std::vector<Real> heights(positions.size());
            std::mt19937_64 random(seed);
            const auto uniform = [&random]()
            {
                return static_cast<Real>(random() >> 11U) * 0x1.0p-53;
            };
            constexpr int k_waveCount = 12;
            for (int wave = 0; wave < k_waveCount; ++wave)
            {
                const Real z = 2 * uniform() - 1;
                const Real azimuth = k_twoPi * uniform();
                const Real equatorialRadius = std::sqrt(std::max(Real{0}, 1 - z * z));
                const Real band = 1 + wave / 4;
                const Vec3 waveVector =
                    (1 + band) * Vec3{equatorialRadius * std::cos(azimuth), equatorialRadius * std::sin(azimuth), z};
                const Real phase = k_twoPi * uniform();
                // Band starts at one and increases with the wave index.
                const Real amplitude = (0.5 + 0.5 * uniform()) / (band * band);
                for (std::size_t vertexIndex = 0; vertexIndex < heights.size(); ++vertexIndex)
                {
                    heights[vertexIndex] += amplitude * std::sin(dot(waveVector, directions[vertexIndex]) + phase);
                }
            }
            const auto [minimum, maximum] = std::minmax_element(heights.begin(), heights.end());
            const Real heightRange = *maximum - *minimum;
            for (std::size_t vertexIndex = 0; vertexIndex < heights.size(); ++vertexIndex)
            {
                const Real fraction = heightRange > 0 ? (heights[vertexIndex] - *minimum) / heightRange : 0.5;
                const Real radius = norm(positions[vertexIndex]) + (1 - fraction) * minimumRadialOffset +
                                    fraction * maximumRadialOffset;
                if (!isFinite(radius) || radius <= 0)
                {
                    throw std::invalid_argument("Random mesh heights must leave every radius positive and finite.");
                }
                positions[vertexIndex] = directions[vertexIndex] * radius;
            }
            return std::make_unique<TriangleMesh>(std::move(positions), std::move(triangles));
        }
    } // namespace

    std::unique_ptr<TriangleMesh> makeRandomShape(
        Real radius, Real minimumRadialOffset, Real maximumRadialOffset, int subdivisionLevel, std::uint64_t seed)
    {
        if (!isFinite(radius) || radius <= 0 || radius + minimumRadialOffset <= 0)
        {
            throw std::invalid_argument("Random sphere mesh needs positive base and deformed radii.");
        }
        return buildRadiallyPerturbedMesh(
            Vec3{radius}, 1, 1, minimumRadialOffset, maximumRadialOffset, subdivisionLevel, seed);
    }

    std::unique_ptr<TriangleMesh> makeRandomShape(
        const Vec3& semiAxes,
        Real equatorialExponent,
        Real polarExponent,
        Real minimumRadialOffset,
        Real maximumRadialOffset,
        int subdivisionLevel,
        std::uint64_t seed)
    {
        return buildRadiallyPerturbedMesh(
            semiAxes, equatorialExponent, polarExponent, minimumRadialOffset, maximumRadialOffset, subdivisionLevel,
            seed);
    }
} // namespace fundem::levelset
