/// @file sphWallSampling.cpp
#include "sph/wall/sphWallSampling.h"

#include "execution/sharedCore/contactDetection.h"
#include "geometry/storage/GeometryStorage.h"
#include "sph/wall/SPHWallNormals.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fundem
{
    namespace
    {
        /// Normalizes a candidate with a finite, usable length.
        bool normalizeWallNormal(Vec3& normal, Real minimumLength = k_defaultTolerance) noexcept
        {
            const Real length = norm(normal);
            if (!(length > minimumLength && length < std::numeric_limits<Real>::infinity()))
            {
                return false;
            }
            normal /= length;
            return true;
        }

        /// Computes the scale of signed-distance roundoff in geometry coordinates.
        Real wallDistanceRoundoff(const LevelSetGeometry& geometry, const Vec3& point) noexcept
        {
            constexpr Real k_roundoffFactor = 32 * std::numeric_limits<Real>::epsilon();
            return k_roundoffFactor *
                   std::max({geometry.gridSpacing(), std::abs(point.x), std::abs(point.y), std::abs(point.z)});
        }

        /// Reads the native signed distance at validated SDF grid coordinates.
        Real wallSignedDistanceAtNode(
            const LevelSetGeometry& geometry, const Real* signedDistances, int x, int y, int z) noexcept
        {
            const auto& sdfGridNodeCountsPerAxis = geometry.gridNodeCountsPerAxis();
            const int sdfGridNodeIndex = (z * sdfGridNodeCountsPerAxis[1] + y) * sdfGridNodeCountsPerAxis[0] + x;
            return signedDistances[sdfGridNodeIndex];
        }

        /// Returns a wall SDF grid node in geometry coordinates.
        Vec3 wallSdfGridNodePosition(const LevelSetGeometry& geometry, int x, int y, int z) noexcept
        {
            return geometry.gridOrigin() +
                   geometry.gridSpacing() * Vec3{static_cast<Real>(x), static_cast<Real>(y), static_cast<Real>(z)};
        }

        /// Evaluates signed distance and its gradient in the wall field.
        /// @param acceptOuterSdfGridFace Uses the adjacent cell for an exact upper SDF grid face when enabled.
        bool evaluateWallField(Real& distance,
                               Vec3& gradient,
                               const Vec3& point,
                               const LevelSetGeometry& geometry,
                               const Real* signedDistances,
                               bool acceptOuterSdfGridFace = true) noexcept
        {
            int sdfCellCornerNodeIndices[8];
            Vec3 nearestSdfGridNodeOffset;
            if (!findSdfInterpolationCell(sdfCellCornerNodeIndices,
                                          nearestSdfGridNodeOffset,
                                          point,
                                          geometry.gridOrigin(),
                                          geometry.gridNodeCountsPerAxis(),
                                          geometry.gridSpacing(),
                                          geometry.inverseGridSpacing()))
            {
                if (!acceptOuterSdfGridFace)
                {
                    return false;
                }
                // Cell lookup uses a half-open domain. Use the adjacent cell for an exact outer SDF grid face.
                Vec3 interiorPoint = point;
                bool onOuterSdfGridFace = false;
                for (int axis = 0; axis < 3; ++axis)
                {
                    const Real sdfGridMinimum = geometry.gridOrigin()[axis];
                    const Real sdfGridMaximum = std::fma(static_cast<Real>(geometry.gridNodeCountsPerAxis()[axis] - 1),
                                                         geometry.gridSpacing(),
                                                         sdfGridMinimum);
                    if (point[axis] == sdfGridMaximum)
                    {
                        interiorPoint[axis] = std::nextafter(sdfGridMaximum, sdfGridMinimum);
                        onOuterSdfGridFace = true;
                    }
                }
                if (!onOuterSdfGridFace || !findSdfInterpolationCell(sdfCellCornerNodeIndices,
                                                                     nearestSdfGridNodeOffset,
                                                                     interiorPoint,
                                                                     geometry.gridOrigin(),
                                                                     geometry.gridNodeCountsPerAxis(),
                                                                     geometry.gridSpacing(),
                                                                     geometry.inverseGridSpacing()))
                {
                    return false;
                }
            }

            Real cornerDistances[8];
            for (int cornerIndex = 0; cornerIndex < 8; ++cornerIndex)
            {
                cornerDistances[cornerIndex] = signedDistances[sdfCellCornerNodeIndices[cornerIndex]];
            }
            using detail::interpolateSignedDistance;
            const Real bottomLeft =
                interpolateSignedDistance(cornerDistances[0], cornerDistances[1], nearestSdfGridNodeOffset.x);
            const Real bottomRight =
                interpolateSignedDistance(cornerDistances[2], cornerDistances[3], nearestSdfGridNodeOffset.x);
            const Real topLeft =
                interpolateSignedDistance(cornerDistances[4], cornerDistances[5], nearestSdfGridNodeOffset.x);
            const Real topRight =
                interpolateSignedDistance(cornerDistances[6], cornerDistances[7], nearestSdfGridNodeOffset.x);
            const Real bottom = interpolateSignedDistance(bottomLeft, bottomRight, nearestSdfGridNodeOffset.y);
            const Real top = interpolateSignedDistance(topLeft, topRight, nearestSdfGridNodeOffset.y);
            distance = interpolateSignedDistance(bottom, top, nearestSdfGridNodeOffset.z);
            const Real dx0 = interpolateSignedDistance(cornerDistances[1] - cornerDistances[0],
                                                       cornerDistances[3] - cornerDistances[2],
                                                       nearestSdfGridNodeOffset.y);
            const Real dx1 = interpolateSignedDistance(cornerDistances[5] - cornerDistances[4],
                                                       cornerDistances[7] - cornerDistances[6],
                                                       nearestSdfGridNodeOffset.y);
            gradient = geometry.inverseGridSpacing() * Vec3{
                interpolateSignedDistance(dx0, dx1, nearestSdfGridNodeOffset.z),
                interpolateSignedDistance(bottomRight - bottomLeft, topRight - topLeft, nearestSdfGridNodeOffset.z),
                top - bottom};
            return true;
        }

        /// Returns the nearest point on a segment.
        Vec3 closestWallEdgePoint(const Vec3& point, const Vec3& first, const Vec3& last) noexcept
        {
            const Vec3 edge = last - first;
            const Real squaredLength = normSquared(edge);
            // Mesh triangles can include duplicate or numerically coincident points.
            const Real fraction =
                squaredLength > 0 ? std::clamp(dot(point - first, edge) / squaredLength, Real{0}, Real{1}) : 0;
            return first + fraction * edge;
        }

        /// Uses the direction from the interior sample to the closest point on the mesh.
        /// @param[out] normal The closest outward mesh normal, if found.
        /// @param position Interior sample in shape coordinates [m].
        /// @param surfaceTriangles Start of the packed surface triangles, or null when empty.
        /// @param surfaceNodes Start of the packed local surface nodes, or null when there are no triangles.
        /// @param surfaceTriangleCount Number of triangles in the shape.
        bool nearestWallMeshNormal(
            Vec3& normal,
            const Vec3& position,
            const SurfaceTriangle* surfaceTriangles,
            const SurfaceNode* surfaceNodes,
            std::size_t surfaceTriangleCount) noexcept
        {
            Real minimumSquaredDistance = std::numeric_limits<Real>::infinity();
            for (std::size_t index = 0; index < surfaceTriangleCount; ++index)
            {
                // GeometryStorage::add validates that all three indices are local to this shape.
                const auto& vertices = surfaceTriangles[index].nodeIndices();
                const Vec3& first = surfaceNodes[vertices[0]].localPosition();
                const Vec3& second = surfaceNodes[vertices[1]].localPosition();
                const Vec3& third = surfaceNodes[vertices[2]].localPosition();
                Vec3 candidate = cross(second - first, third - first);
                if (!normalizeWallNormal(candidate, 0))
                {
                    continue;
                }
                const Real signedPlaneDistance = dot(position - first, candidate);
                const Vec3 projected = position - signedPlaneDistance * candidate;
                const bool projectedInside = dot(cross(second - first, projected - first), candidate) >= 0 &&
                                             dot(cross(third - second, projected - second), candidate) >= 0 &&
                                             dot(cross(first - third, projected - third), candidate) >= 0;
                Vec3 closest = projected;
                if (!projectedInside)
                {
                    const Vec3 edges[]{closestWallEdgePoint(position, first, second),
                                       closestWallEdgePoint(position, second, third),
                                       closestWallEdgePoint(position, third, first)};
                    closest = *std::min_element(std::begin(edges), std::end(edges),
                        [&](const Vec3& a, const Vec3& b)
                        { return distanceSquared(position, a) < distanceSquared(position, b); });
                }
                const Real squaredDistance = distanceSquared(position, closest);
                if (squaredDistance < minimumSquaredDistance)
                {
                    minimumSquaredDistance = squaredDistance;
                    normal = closest - position;
                    if (!normalizeWallNormal(normal, std::numeric_limits<Real>::epsilon()))
                    {
                        normal = candidate;
                    }
                    else if (dot(normal, candidate) < 0)
                    {
                        normal = -normal;
                    }
                }
            }
            return minimumSquaredDistance < std::numeric_limits<Real>::infinity();
        }

        /// Uses the closest sign-changing native edge for the outward normal.
        bool nearestWallSdfNormal(Vec3& normal,
                                  const Vec3& position,
                                  const LevelSetGeometry& geometry,
                                  const Real* signedDistances) noexcept
        {
            Real minimumSquaredDistance = std::numeric_limits<Real>::infinity();
            const auto& sdfGridNodeCountsPerAxis = geometry.gridNodeCountsPerAxis();
            for (int z = 0; z < sdfGridNodeCountsPerAxis[2]; ++z)
            {
                for (int y = 0; y < sdfGridNodeCountsPerAxis[1]; ++y)
                {
                    for (int x = 0; x < sdfGridNodeCountsPerAxis[0]; ++x)
                    {
                        const int sdfGridCoordinates[3]{x, y, z};
                        const Real firstDistance = wallSignedDistanceAtNode(geometry, signedDistances, x, y, z);
                        for (int axis = 0; axis < 3; ++axis)
                        {
                            if (sdfGridCoordinates[axis] == sdfGridNodeCountsPerAxis[axis] - 1)
                            {
                                continue;
                            }
                            const Real nextDistance = wallSignedDistanceAtNode(
                                geometry, signedDistances, x + (axis == 0), y + (axis == 1), z + (axis == 2));
                            if ((firstDistance < 0) == (nextDistance < 0))
                            {
                                continue;
                            }
                            Vec3 edgeIntersection = wallSdfGridNodePosition(geometry, x, y, z);
                            // On a sign-changing edge firstDistance - nextDistance is nonzero.
                            edgeIntersection[axis] +=
                                geometry.gridSpacing() * (firstDistance / (firstDistance - nextDistance));
                            const Real squaredDistance = distanceSquared(position, edgeIntersection);
                            if (squaredDistance >= minimumSquaredDistance)
                            {
                                continue;
                            }
                            Vec3 candidate = edgeIntersection - position;
                            if (!normalizeWallNormal(candidate, std::numeric_limits<Real>::epsilon()))
                            {
                                candidate = {};
                                candidate[axis] = nextDistance > firstDistance ? 1 : -1;
                            }
                            minimumSquaredDistance = squaredDistance;
                            normal = candidate;
                        }
                    }
                }
            }
            return minimumSquaredDistance < std::numeric_limits<Real>::infinity();
        }

        /// Bounds all cells that can contain negative trilinear distance and checks enclosure.
        void findWallInteriorBounds(Vec3& minimum,
                                    Vec3& maximum,
                                    const LevelSetGeometry& geometry,
                                    const Real* signedDistances)
        {
            const auto& sdfGridNodeCountsPerAxis = geometry.gridNodeCountsPerAxis();
            int firstInteriorNode[3]{
                sdfGridNodeCountsPerAxis[0], sdfGridNodeCountsPerAxis[1], sdfGridNodeCountsPerAxis[2]};
            int lastInteriorNode[3]{-1, -1, -1};
            for (int z = 0; z < sdfGridNodeCountsPerAxis[2]; ++z)
            {
                for (int y = 0; y < sdfGridNodeCountsPerAxis[1]; ++y)
                {
                    for (int x = 0; x < sdfGridNodeCountsPerAxis[0]; ++x)
                    {
                        if (wallSignedDistanceAtNode(geometry, signedDistances, x, y, z) >= 0)
                        {
                            continue;
                        }
                        const int sdfGridNodeCoordinates[3]{x, y, z};
                        for (int axis = 0; axis < 3; ++axis)
                        {
                            if (sdfGridNodeCoordinates[axis] == 0 ||
                                sdfGridNodeCoordinates[axis] == sdfGridNodeCountsPerAxis[axis] - 1)
                            {
                                throw std::invalid_argument("SPH wall level set intersects the edge of its field.");
                            }
                            firstInteriorNode[axis] = std::min(firstInteriorNode[axis], sdfGridNodeCoordinates[axis]);
                            lastInteriorNode[axis] = std::max(lastInteriorNode[axis], sdfGridNodeCoordinates[axis]);
                        }
                    }
                }
            }
            if (lastInteriorNode[0] < 0)
            {
                throw std::invalid_argument("SPH wall shape has no resolvable solid interior.");
            }

            // A SDF cell can have negative trilinear distance only if it touches a negative node.
            minimum = wallSdfGridNodePosition(
                geometry, firstInteriorNode[0] - 1, firstInteriorNode[1] - 1, firstInteriorNode[2] - 1);
            maximum = wallSdfGridNodePosition(
                geometry, lastInteriorNode[0] + 1, lastInteriorNode[1] + 1, lastInteriorNode[2] + 1);
        }

        /// Finds an outward normal by projecting to the surface or using a nearby unambiguous face.
        /// @param position Interior sample in shape coordinates [m].
        /// @param geometry Metadata for the wall shape.
        /// @param signedDistances Packed signed distance samples for the shape [m].
        /// @param surfaceTriangles Start of the packed surface triangles, or null when empty.
        /// @param surfaceNodes Start of the packed local surface nodes, or null when there are no triangles.
        /// @param surfaceTriangleCount Number of triangles in the shape.
        Vec3 computeWallSurfaceNormal(
            const Vec3& position,
            const LevelSetGeometry& geometry,
            const Real* signedDistances,
            const SurfaceTriangle* surfaceTriangles,
            const SurfaceNode* surfaceNodes,
            std::size_t surfaceTriangleCount)
        {
            Vec3 normal{};
            // Few-facet walls can use their exact face winding at essentially the cost of SDF projection.
            constexpr std::size_t k_directTriangleLimit = 32;
            const bool searchMeshFirst = surfaceTriangleCount <= k_directTriangleLimit;
            if (searchMeshFirst &&
                nearestWallMeshNormal(normal, position, surfaceTriangles, surfaceNodes, surfaceTriangleCount))
            {
                return normal;
            }

            Vec3 surfacePoint = position;
            Vec3 gradient{};
            Real distance{};
            constexpr int k_projectionIterations = 6;
            constexpr Real k_projectionToleranceFraction = 0.01;
            for (int iteration = 0; iteration < k_projectionIterations; ++iteration)
            {
                if (!evaluateWallField(distance, gradient, surfacePoint, geometry, signedDistances) ||
                    !normalizeWallNormal(gradient))
                {
                    break;
                }
                if (std::abs(distance) <= k_projectionToleranceFraction * geometry.gridSpacing())
                {
                    normal = surfacePoint - distance * gradient - position;
                    return normalizeWallNormal(normal, std::numeric_limits<Real>::epsilon()) ? normal : gradient;
                }
                surfacePoint -= distance * gradient;
            }

            if ((!searchMeshFirst &&
                 nearestWallMeshNormal(normal, position, surfaceTriangles, surfaceNodes, surfaceTriangleCount)) ||
                nearestWallSdfNormal(normal, position, geometry, signedDistances))
            {
                return normal;
            }
            throw std::invalid_argument("SPH wall shape has no resolvable outward surface normal.");
        }

        /// Transforms the local physical box into an axis-aligned box relative to the world lattice origin.
        void findWorldLatticeBounds(Vec3& minimum,
                                    Vec3& maximum,
                                    const Vec3& localMinimum,
                                    const Vec3& localMaximum,
                                    const Vec3& ownerOffset,
                                    const Quaternion& ownerOrientation)
        {
            const Real initialBound = std::numeric_limits<Real>::infinity();
            minimum = {initialBound, initialBound, initialBound};
            maximum = -minimum;
            for (int cornerIndex = 0; cornerIndex < 8; ++cornerIndex)
            {
                const Vec3 localCorner{(cornerIndex & 1) != 0 ? localMaximum.x : localMinimum.x,
                                       (cornerIndex & 2) != 0 ? localMaximum.y : localMinimum.y,
                                       (cornerIndex & 4) != 0 ? localMaximum.z : localMinimum.z};
                const Vec3 corner = ownerOffset + rotateUnit(ownerOrientation, localCorner);
                minimum = componentMin(minimum, corner);
                maximum = componentMax(maximum, corner);
            }
        }

        /// Tests the local box with room for the roundoff from the pose transform.
        bool isWithinWallBounds(const Vec3& position, const Vec3& minimum, const Vec3& maximum, Real tolerance) noexcept
        {
            return position.x >= minimum.x - tolerance && position.x <= maximum.x + tolerance &&
                   position.y >= minimum.y - tolerance && position.y <= maximum.y + tolerance &&
                   position.z >= minimum.z - tolerance && position.z <= maximum.z + tolerance;
        }

    } // namespace

    void sampleLevelSetWall(
        std::vector<WallSample>& samples,
        const GeometryStorage& geometries,
        const WallMotion& initialMotion,
        const Vec3& wallLatticeOrigin,
        int geometryIndex,
        Real wallSampleSpacing,
        std::size_t ownerIndex,
        bool moving,
        const SPHWallNormalShape* normalShape,
        const Vec3* sphinxsysLatticeOrigin)
    {
        if (geometryIndex < 0)
        {
            throw std::out_of_range("SPH wall geometry index cannot be negative.");
        }
        const Vec3 ownerOffset = initialMotion.position_ - wallLatticeOrigin;
        const Quaternion& orientation = initialMotion.orientation_;
        if (!isFinite(ownerOffset) || !(std::abs(normSquared(orientation) - 1) <= k_defaultTolerance))
        {
            throw std::invalid_argument(
                "SPH wall sampling requires a finite world lattice offset and unit orientation.");
        }
        const Real volume = wallSampleSpacing * wallSampleSpacing * wallSampleSpacing;
        if (!(wallSampleSpacing > 0 && volume > 0 && isFinite(volume)))
        {
            throw std::invalid_argument("SPH wall spacing and sample volume must be finite and positive.");
        }

        const std::size_t shapeIndex = static_cast<std::size_t>(geometryIndex);
        const auto& geometry = geometries.geometry(shapeIndex);
        const auto* signedDistances = geometries.signedDistanceData(shapeIndex);
        // Borrow contiguous shape ranges once. Nonempty triangles reference a nonempty node range.
        const auto surfaceTriangleCount = geometries.surfaceTriangleCount(shapeIndex);
        const auto* surfaceTriangles = surfaceTriangleCount == 0 ? nullptr : &geometries.surfaceTriangle(shapeIndex, 0);
        const auto* surfaceNodes = surfaceTriangleCount == 0 ? nullptr : &geometries.surfaceNode(shapeIndex, 0);
        const auto localBox = normalShape ? std::nullopt : findSPHWallBox(geometries, shapeIndex);
        if (localBox)
        {
            normalShape = &*localBox;
        }
        Vec3 localMinimum;
        Vec3 localMaximum;
        findWallInteriorBounds(localMinimum, localMaximum, geometry, signedDistances);
        Vec3 latticeMinimum;
        Vec3 latticeMaximum;
        findWorldLatticeBounds(latticeMinimum, latticeMaximum, localMinimum, localMaximum, ownerOffset, orientation);
        const Real halfSampleSpacing = 0.5 * wallSampleSpacing;
        bool matchesSphinxsysLattice = sphinxsysLatticeOrigin != nullptr;
        Vec3 sphinxsysIndexOffset{};
        if (matchesSphinxsysLattice)
        {
            // Spacing was checked above. Only reindex the normal probe when the lattices coincide.
            const Vec3 latticeIndexOffset = (wallLatticeOrigin - *sphinxsysLatticeOrigin) / wallSampleSpacing;
            sphinxsysIndexOffset = {
                std::round(latticeIndexOffset.x), std::round(latticeIndexOffset.y), std::round(latticeIndexOffset.z)};
            const Real tolerance = 64 * std::numeric_limits<Real>::epsilon() *
                                   std::max({Real{1},
                                             std::abs(latticeIndexOffset.x),
                                             std::abs(latticeIndexOffset.y),
                                             std::abs(latticeIndexOffset.z)});
            matchesSphinxsysLattice = norm(latticeIndexOffset - sphinxsysIndexOffset) <= tolerance;
        }

        int latticeBegin[3];
        int latticeEnd[3];
        for (int axis = 0; axis < 3; ++axis)
        {
            // Spacing was checked above. Round the range outward before mapping centers to geometry coordinates.
            const Real lower = std::floor(latticeMinimum[axis] / wallSampleSpacing - 0.5);
            const Real upper = std::ceil(latticeMaximum[axis] / wallSampleSpacing - 0.5) + 1;
            if (!(lower >= std::numeric_limits<int>::min() && upper <= std::numeric_limits<int>::max() &&
                  lower < upper))
            {
                throw std::length_error("SPH wall lattice exceeds its supported index range.");
            }
            latticeBegin[axis] = static_cast<int>(lower);
            latticeEnd[axis] = static_cast<int>(upper);
        }

        const std::int64_t sliceCount = static_cast<std::int64_t>(latticeEnd[2]) - latticeBegin[2];
        std::vector<std::vector<WallSample>> sliceSamples(static_cast<std::size_t>(sliceCount));
        std::vector<std::exception_ptr> sliceErrors(sliceSamples.size());
#ifdef _OPENMP
        const Real candidateCount = (static_cast<Real>(latticeEnd[0]) - latticeBegin[0]) *
                                    (static_cast<Real>(latticeEnd[1]) - latticeBegin[1]) *
                                    static_cast<Real>(sliceCount);
        const int threadCount = static_cast<int>(std::min<std::int64_t>(sliceCount, omp_get_max_threads()));
#pragma omp parallel for schedule(static) if (threadCount > 1 && candidateCount >= 1024) num_threads(threadCount)
#endif
        for (std::int64_t sliceOffset = 0; sliceOffset < sliceCount; ++sliceOffset)
        {
            const auto sliceIndex = static_cast<std::size_t>(sliceOffset);
            const int z = static_cast<int>(latticeBegin[2] + sliceOffset);
            auto& sampled = sliceSamples[sliceIndex];
            try
            {
                for (int y = latticeBegin[1]; y < latticeEnd[1]; ++y)
                {
                    for (int x = latticeBegin[0]; x < latticeEnd[0]; ++x)
                    {
                        const Vec3 latticeCenter = wallSampleSpacing * Vec3{x + 0.5, y + 0.5, z + 0.5};
                        const Vec3 center = inverseRotateUnit(orientation, latticeCenter - ownerOffset);
                        const Real tolerance = wallDistanceRoundoff(geometry, center);
                        if (!isWithinWallBounds(center, localMinimum, localMaximum, tolerance))
                        {
                            continue;
                        }

                        Real distance{};
                        Vec3 gradient{};
                        if (evaluateWallField(distance, gradient, center, geometry, signedDistances, false) &&
                            distance < 0)
                        {
                            WallSample sample{};
                            sample.ownerIndex_ = ownerIndex;
                            sample.localPosition_ = center;
                            bool foundNormal = false;
                            if (normalShape)
                            {
                                Vec3 probe = wallLatticeOrigin + latticeCenter;
                                if (matchesSphinxsysLattice)
                                {
                                    // Evaluate the SPHinXsys cell's lower corner before adding the half spacing.
                                    const Vec3 sphLatticeCoordinates = Vec3{static_cast<Real>(x), static_cast<Real>(y),
                                                            static_cast<Real>(z)} + sphinxsysIndexOffset;
                                    probe = *sphinxsysLatticeOrigin + wallSampleSpacing * sphLatticeCoordinates +
                                            Vec3{halfSampleSpacing};
                                }
                                foundNormal =
                                    computeSPHBoxNormal(sample.localNormal_, *normalShape, initialMotion, probe);
                            }
                            if (!foundNormal)
                            {
                                sample.localNormal_ = computeWallSurfaceNormal(center,
                                                                              geometry,
                                                                              signedDistances,
                                                                              surfaceTriangles,
                                                                              surfaceNodes,
                                                                              surfaceTriangleCount);
                            }
                            sample.volume_ = volume;
                            sample.moving_ = moving;
                            sampled.push_back(sample);
                        }
                    }
                }
            }
            catch (...)
            {
                sliceErrors[sliceIndex] = std::current_exception();
            }
        }

        const std::size_t previousSize = samples.size();
        std::size_t newSize = previousSize;
        for (std::size_t sliceIndex = 0; sliceIndex < sliceSamples.size(); ++sliceIndex)
        {
            if (sliceErrors[sliceIndex])
            {
                std::rethrow_exception(sliceErrors[sliceIndex]);
            }
            const std::size_t sampleCount = sliceSamples[sliceIndex].size();
            if (sampleCount > samples.max_size() - newSize)
            {
                throw std::length_error("SPH wall samples exceed the supported count.");
            }
            newSize += sampleCount;
        }
        if (newSize == previousSize)
        {
            throw std::invalid_argument("SPH wall geometry produced no interior lattice samples.");
        }

        // Grow once before copying the nonthrowing sample values in lattice order.
        samples.resize(newSize);
        WallSample* destination = samples.data() + previousSize;
        for (const auto& sampled : sliceSamples)
        {
            destination = std::copy(sampled.begin(), sampled.end(), destination);
        }
    }

    void transformWallSample(
        Vec3& position,
        Vec3& normal,
        Vec3& velocity,
        Vec3& acceleration,
        const WallSample& sample,
        const WallMotion& motion) noexcept
    {
        const Vec3 offset = rotateUnit(motion.orientation_, sample.localPosition_);
        const Vec3 rotationalVelocity = cross(motion.angularVelocity_, offset);
        position = motion.position_ + offset;
        normal = rotateUnit(motion.orientation_, sample.localNormal_);
        velocity = motion.linearVelocity_ + rotationalVelocity;
        acceleration = motion.linearAcceleration_ + cross(motion.angularAcceleration_, offset) +
                       cross(motion.angularVelocity_, rotationalVelocity);
    }
} // namespace fundem
