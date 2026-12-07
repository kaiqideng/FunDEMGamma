/// @file SPHWallSampler.cpp
#include "execution/cpu/SPHWallSampler.h"

#include "execution/sharedCore/contactDetection.h"
#include "geometry/storage/GeometryStorage.h"
#include "particle/storage/SPHWallParticleStorage.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace fundem
{
    namespace
    {
        /// Axis-aligned integration region in the geometry frame.
        class WallBox
        {
        public:
            Vec3 minimum{std::numeric_limits<Real>::infinity(), std::numeric_limits<Real>::infinity(),
                         std::numeric_limits<Real>::infinity()};
            Vec3 maximum{-std::numeric_limits<Real>::infinity(), -std::numeric_limits<Real>::infinity(),
                         -std::numeric_limits<Real>::infinity()};

            /// Extends this region to include one local point [m].
            void include(const Vec3& point) noexcept
            {
                for (int axis = 0; axis < 3; ++axis)
                {
                    minimum[axis] = std::min(minimum[axis], point[axis]);
                    maximum[axis] = std::max(maximum[axis], point[axis]);
                }
            }

            /// Returns whether this region has a finite, positive extent along all axes.
            bool isValid() const noexcept
            {
                return isFinite(minimum) && isFinite(maximum) &&
                       minimum.x < maximum.x && minimum.y < maximum.y && minimum.z < maximum.z;
            }

            /// Returns a corner in x-fastest order.
            Vec3 corner(int index) const noexcept
            {
                return {index & 1 ? maximum.x : minimum.x, index & 2 ? maximum.y : minimum.y,
                        index & 4 ? maximum.z : minimum.z};
            }
        };

        /// Reads the physical wall's interpolated field independently of contact acceptance.
        class WallField
        {
        public:
            /// Borrows one stored shape and its distance samples for this sampling operation.
            WallField(const GeometryStorage& shapes, std::size_t shapeIndex)
                : shapes_(shapes), shapeIndex_(shapeIndex), shape_(shapes.geometry(shapeIndex)),
                  distances_(shapes.signedDistanceData(shapeIndex))
            {
            }

            /// Returns the input level-set lattice spacing [m].
            Real spacing() const noexcept
            {
                return shape_.gridSpacing();
            }

            /// Bounds the physical surface, using the sign-changing region for SDF-only input.
            WallBox physicalBounds() const
            {
                WallBox bounds;
                const std::size_t surfaceNodeCount = shapes_.surfaceNodeCount(shapeIndex_);
                for (std::size_t index = 0; index < surfaceNodeCount; ++index)
                {
                    bounds.include(shapes_.surfaceNode(shapeIndex_, index).localPosition());
                }
                if (shapes_.surfaceTriangleCount(shapeIndex_) != 0 && bounds.isValid())
                {
                    return bounds;
                }

                const auto& counts = shape_.gridNodeCountsPerAxis();
                const Vec3 margin{spacing(), spacing(), spacing()};
                for (int z = 0; z < counts[2]; ++z)
                {
                    for (int y = 0; y < counts[1]; ++y)
                    {
                        for (int x = 0; x < counts[0]; ++x)
                        {
                            const Real distance = gridDistance(x, y, z);
                            if (distance >= 0)
                            {
                                continue;
                            }
                            const Vec3 point = gridPosition(x, y, z);
                            if (distance >= -distanceRoundoff(point))
                            {
                                continue;
                            }
                            if (x == 0 || y == 0 || z == 0 ||
                                x == counts[0] - 1 || y == counts[1] - 1 || z == counts[2] - 1)
                            {
                                throw std::invalid_argument("SPH wall level set intersects the edge of its field.");
                            }
                            bounds.include(point - margin);
                            bounds.include(point + margin);
                        }
                    }
                }
                if (!bounds.isValid())
                {
                    throw std::invalid_argument("SPH wall shape has no resolvable solid interior.");
                }
                return bounds;
            }

            /// Evaluates signed distance and its gradient at an in-field local point.
            /// Returns false outside the closed collection of interpolation cells.
            bool evaluate(Real& distance, Vec3& gradient, const Vec3& point) const noexcept
            {
                int corners[8];
                Vec3 fraction;
                if (!findLevelSetCell(corners, fraction, point, shape_.gridOrigin(), shape_.gridNodeCountsPerAxis(),
                                      shape_.gridSpacing(), shape_.inverseGridSpacing()))
                {
                    // Cell lookup uses a half-open domain. Use the adjacent cell for an exact outer grid face.
                    Vec3 interiorPoint = point;
                    bool onOuterGridFace = false;
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        const Real origin = shape_.gridOrigin()[axis];
                        const Real maximum = std::fma(static_cast<Real>(shape_.gridNodeCountsPerAxis()[axis] - 1),
                                                 shape_.gridSpacing(), origin);
                        if (point[axis] == maximum)
                        {
                            interiorPoint[axis] = std::nextafter(maximum, origin);
                            onOuterGridFace = true;
                        }
                    }
                    if (!onOuterGridFace ||
                        !findLevelSetCell(corners, fraction, interiorPoint, shape_.gridOrigin(),
                                          shape_.gridNodeCountsPerAxis(), shape_.gridSpacing(),
                                          shape_.inverseGridSpacing()))
                    {
                        return false;
                    }
                }

                Real values[8];
                for (int cornerIndex = 0; cornerIndex < 8; ++cornerIndex)
                {
                    values[cornerIndex] = distances_[corners[cornerIndex]].value();
                }
                const Real bottomLeft = lerp(values[0], values[1], fraction.x);
                const Real bottomRight = lerp(values[2], values[3], fraction.x);
                const Real topLeft = lerp(values[4], values[5], fraction.x);
                const Real topRight = lerp(values[6], values[7], fraction.x);
                const Real bottom = lerp(bottomLeft, bottomRight, fraction.y);
                const Real top = lerp(topLeft, topRight, fraction.y);
                distance = lerp(bottom, top, fraction.z);
                gradient = shape_.inverseGridSpacing() * Vec3{
                    lerp(lerp(values[1] - values[0], values[3] - values[2], fraction.y),
                         lerp(values[5] - values[4], values[7] - values[6], fraction.y), fraction.z),
                    lerp(bottomRight - bottomLeft, topRight - topLeft, fraction.z),
                    top - bottom
                };
                return true;
            }

            /// Returns the signed distance at a quadrature corner within the represented shape domain.
            Real distanceAt(const Vec3& point) const
            {
                Real distance{};
                Vec3 gradient{};
                if (!evaluate(distance, gradient, point))
                {
                    throw std::invalid_argument("SPH wall physical bounds exceed the level-set field.");
                }
                return std::abs(distance) <= distanceRoundoff(point) ? 0 : distance;
            }

            /// Computes exact bounds of the trilinear field on a quadrature box.
            /// Each native-cell intersection is a box. Its extrema are at its corners.
            /// @param[out] minimum Lower bound on the signed distance [m].
            /// @param[out] maximum Upper bound on the signed distance [m].
            /// @param box Integration region inside the level-set field.
            void signedDistanceBounds(Real& minimum, Real& maximum, const WallBox& box) const
            {
                int firstInteriorNode[3];
                int interiorNodeCount[3];
                for (int axis = 0; axis < 3; ++axis)
                {
                    const Real origin = shape_.gridOrigin()[axis];
                    const Real inverseSpacing = shape_.inverseGridSpacing();
                    const Real lower = snapGridCoordinate((box.minimum[axis] - origin) * inverseSpacing);
                    const Real upper = snapGridCoordinate((box.maximum[axis] - origin) * inverseSpacing);
                    firstInteriorNode[axis] = static_cast<int>(std::floor(lower)) + 1;
                    const int end = static_cast<int>(std::ceil(upper));
                    interiorNodeCount[axis] = std::max(0, end - firstInteriorNode[axis]);
                }

                minimum = std::numeric_limits<Real>::infinity();
                maximum = -minimum;
                for (int z = 0; z <= interiorNodeCount[2] + 1; ++z)
                {
                    for (int y = 0; y <= interiorNodeCount[1] + 1; ++y)
                    {
                        for (int x = 0; x <= interiorNodeCount[0] + 1; ++x)
                        {
                            const int coordinateIndices[3]{x, y, z};
                            Vec3 point;
                            for (int axis = 0; axis < 3; ++axis)
                            {
                                const int index = coordinateIndices[axis];
                                if (index == 0)
                                {
                                    point[axis] = box.minimum[axis];
                                }
                                else if (index > interiorNodeCount[axis])
                                {
                                    point[axis] = box.maximum[axis];
                                }
                                else
                                {
                                    const auto gridIndex = static_cast<Real>(firstInteriorNode[axis] + index - 1);
                                    point[axis] = std::fma(gridIndex, spacing(), shape_.gridOrigin()[axis]);
                                }
                            }

                            const Real distance = distanceAt(point);
                            minimum = std::min(minimum, distance);
                            maximum = std::max(maximum, distance);
                        }
                    }
                }
            }

            /// Finds a representative outward normal on the interface, including medial-axis fallback.
            /// @param position Interior centroid of the sampled solid volume [m].
            Vec3 surfaceNormal(const Vec3& position) const
            {
                Vec3 normal{};
                // Few-facet walls can use their exact face winding at essentially the cost of SDF projection.
                constexpr std::size_t k_directTriangleLimit = 32;
                const auto triangleCount = shapes_.surfaceTriangleCount(shapeIndex_);
                if (triangleCount <= k_directTriangleLimit && nearestMeshNormal(normal, position))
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
                    if (!evaluate(distance, gradient, surfacePoint) || !tryNormalize(gradient))
                    {
                        break;
                    }
                    if (std::abs(distance) <= k_projectionToleranceFraction * spacing())
                    {
                        return gradient;
                    }
                    surfacePoint -= distance * gradient;
                }

                if (nearestMeshNormal(normal, position) || nearestGridNormal(normal, position))
                {
                    return normal;
                }
                throw std::invalid_argument("SPH wall shape has no resolvable outward surface normal.");
            }

        private:
            /// Computes the roundoff scale of a distance evaluation in local coordinates [m].
            Real distanceRoundoff(const Vec3& point) const noexcept
            {
                constexpr Real k_roundoffFactor = 32 * std::numeric_limits<Real>::epsilon();
                return k_roundoffFactor *
                       std::max({spacing(), std::abs(point.x), std::abs(point.y), std::abs(point.z)});
            }

            /// Removes grid-coordinate roundoff near a native node before forming conservative index bounds.
            static Real snapGridCoordinate(Real coordinate) noexcept
            {
                constexpr Real k_roundoffFactor = 32 * std::numeric_limits<Real>::epsilon();
                const Real nearest = std::round(coordinate);
                return std::abs(nearest - coordinate) <= k_roundoffFactor * std::max(Real{1}, std::abs(coordinate))
                    ? nearest : coordinate;
            }

            /// Interpolates finite distances sharing the coordinate fraction.
            static Real lerp(Real lower, Real upper, Real fraction) noexcept
            {
                return lower + (upper - lower) * fraction;
            }

            /// Returns a native sample value [m] at validated indices.
            Real gridDistance(int x, int y, int z) const noexcept
            {
                const auto& counts = shape_.gridNodeCountsPerAxis();
                const int index = (z * counts[1] + y) * counts[0] + x;
                return distances_[index].value();
            }

            /// Returns a native sample point [m] in the geometry frame.
            Vec3 gridPosition(int x, int y, int z) const noexcept
            {
                return shape_.gridOrigin() + shape_.gridSpacing() *
                       Vec3{static_cast<Real>(x), static_cast<Real>(y), static_cast<Real>(z)};
            }

            /// Returns the point-to-segment squared distance for the specified triangle edge [m²].
            static Real edgeDistanceSquared(const Vec3& point, const Vec3& first, const Vec3& last) noexcept
            {
                const Vec3 edge = last - first;
                const Real squaredLength = normSquared(edge);
                // Mesh triangles can include duplicate or numerically coincident points.
                const Real fraction = squaredLength > 0
                    ? std::clamp(dot(point - first, edge) / squaredLength, Real{0}, Real{1}) : 0;
                return distanceSquared(point, first + fraction * edge);
            }

            /// Uses the closest valid oriented mesh triangle when projection hits an ambiguous SDF gradient.
            bool nearestMeshNormal(Vec3& normal, const Vec3& position) const
            {
                Real bestDistance = std::numeric_limits<Real>::infinity();
                const std::size_t triangleCount = shapes_.surfaceTriangleCount(shapeIndex_);
                for (std::size_t index = 0; index < triangleCount; ++index)
                {
                    const auto& vertices = shapes_.surfaceTriangle(shapeIndex_, index).nodeIndices();
                    const Vec3& first = shapes_.surfaceNode(shapeIndex_, vertices[0]).localPosition();
                    const Vec3& second = shapes_.surfaceNode(shapeIndex_, vertices[1]).localPosition();
                    const Vec3& third = shapes_.surfaceNode(shapeIndex_, vertices[2]).localPosition();
                    Vec3 candidate = cross(second - first, third - first);
                    if (!tryNormalize(candidate, 0))
                    {
                        continue;
                    }
                    const Real signedPlaneDistance = dot(position - first, candidate);
                    const Vec3 projected = position - signedPlaneDistance * candidate;
                    const bool projectedInside =
                        dot(cross(second - first, projected - first), candidate) >= 0 &&
                        dot(cross(third - second, projected - second), candidate) >= 0 &&
                        dot(cross(first - third, projected - third), candidate) >= 0;
                    const Real squaredDistance = projectedInside ? signedPlaneDistance * signedPlaneDistance :
                        std::min({edgeDistanceSquared(position, first, second),
                                  edgeDistanceSquared(position, second, third),
                                  edgeDistanceSquared(position, third, first)});
                    const Real roundoff = distanceRoundoff(position) * (spacing() + std::sqrt(squaredDistance));
                    if (squaredDistance + roundoff < bestDistance)
                    {
                        bestDistance = squaredDistance;
                        normal = candidate;
                    }
                }
                return isFinite(bestDistance);
            }

            /// Uses a nearest sign-changing native edge when no valid mesh normal is available.
            bool nearestGridNormal(Vec3& normal, const Vec3& position) const noexcept
            {
                Real bestDistance = std::numeric_limits<Real>::infinity();
                const auto& counts = shape_.gridNodeCountsPerAxis();
                for (int z = 0; z < counts[2]; ++z)
                {
                    for (int y = 0; y < counts[1]; ++y)
                    {
                        for (int x = 0; x < counts[0]; ++x)
                        {
                            const int indices[3]{x, y, z};
                            const Real firstDistance = gridDistance(x, y, z);
                            for (int axis = 0; axis < 3; ++axis)
                            {
                                if (indices[axis] == counts[axis] - 1)
                                {
                                    continue;
                                }
                                const Real nextDistance = gridDistance(x + (axis == 0), y + (axis == 1),
                                                                       z + (axis == 2));
                                if ((firstDistance < 0) == (nextDistance < 0))
                                {
                                    continue;
                                }
                                Vec3 surface = gridPosition(x, y, z);
                                // On a sign-changing edge firstDistance - nextDistance is nonzero.
                                surface[axis] += spacing() * (firstDistance / (firstDistance - nextDistance));
                                const Real squaredDistance = distanceSquared(position, surface);
                                if (squaredDistance >= bestDistance)
                                {
                                    continue;
                                }
                                Vec3 candidate{};
                                Real distance{};
                                if (!evaluate(distance, candidate, surface) || !tryNormalize(candidate))
                                {
                                    candidate = {};
                                    candidate[axis] = nextDistance > firstDistance ? 1 : -1;
                                }
                                bestDistance = squaredDistance;
                                normal = candidate;
                            }
                        }
                    }
                }
                return isFinite(bestDistance);
            }

            const GeometryStorage& shapes_;   ///< Borrowed shape and surface collection.
            std::size_t shapeIndex_;          ///< Index into the borrowed collection.
            const LevelSetGeometry& shape_;   ///< Borrowed level-set metadata.
            const SignedDistance* distances_; ///< Contiguous native grid samples.
        };

        /// Accumulates volume and first moment of a clipped tetrahedron.
        class SolidIntegral
        {
        public:
            /// Integrates one tetrahedron into the current disjoint collection.
            void add(const Vec3& first, const Vec3& second, const Vec3& third, const Vec3& fourth) noexcept
            {
                // The tetrahedron volume is the absolute scalar triple product divided by six.
                const Real part = std::abs(dot(second - first, cross(third - first, fourth - first))) / 6;
                volume += part;
                firstMoment += (part * 0.25) * (first + second + third + fourth);
            }

            Real volume{};       ///< Solid volume [m³].
            Vec3 firstMoment{};  ///< First moment of volume [m⁴].
        };

        /// Stores one linear distance sample at a tetrahedron vertex.
        class WallVertex
        {
        public:
            Vec3 position{};  ///< Local position [m].
            Real distance{};  ///< Signed distance [m].
        };

        /// Returns the zero of linear distance on an interior-to-exterior edge.
        Vec3 findEdgeCrossing(const WallVertex& interior, const WallVertex& exterior) noexcept
        {
            // The interior distance is strictly negative and the exterior distance is nonnegative.
            const Real fraction = interior.distance / (interior.distance - exterior.distance);
            return interior.position + fraction * (exterior.position - interior.position);
        }

        /// Integrates the negative half of a tetrahedron under its linear signed-distance interpolant.
        SolidIntegral integrateSolidTetrahedron(const std::array<WallVertex, 4>& vertices) noexcept
        {
            std::array<WallVertex, 4> interior;
            std::array<WallVertex, 4> exterior;
            std::size_t interiorCount = 0;
            std::size_t exteriorCount = 0;
            for (const WallVertex& vertex : vertices)
            {
                if (vertex.distance < 0)
                {
                    interior[interiorCount++] = vertex;
                }
                else
                {
                    exterior[exteriorCount++] = vertex;
                }
            }

            SolidIntegral result;
            const Vec3& first = interior[0].position;
            const Vec3& second = interior[1].position;
            const Vec3& third = interior[2].position;
            switch (interiorCount)
            {
            case 1:
                result.add(first, findEdgeCrossing(interior[0], exterior[0]),
                           findEdgeCrossing(interior[0], exterior[1]), findEdgeCrossing(interior[0], exterior[2]));
                break;
            case 2:
            {
                const Vec3 firstCut = findEdgeCrossing(interior[0], exterior[0]);
                const Vec3 secondCut = findEdgeCrossing(interior[0], exterior[1]);
                const Vec3 thirdCut = findEdgeCrossing(interior[1], exterior[0]);
                const Vec3 fourthCut = findEdgeCrossing(interior[1], exterior[1]);
                result.add(first, firstCut, secondCut, second);
                result.add(firstCut, secondCut, second, thirdCut);
                result.add(secondCut, second, thirdCut, fourthCut);
                break;
            }
            case 3:
            {
                const Vec3 firstCut = findEdgeCrossing(interior[0], exterior[0]);
                const Vec3 secondCut = findEdgeCrossing(interior[1], exterior[0]);
                const Vec3 thirdCut = findEdgeCrossing(interior[2], exterior[0]);
                result.add(first, second, third, firstCut);
                result.add(second, third, firstCut, secondCut);
                result.add(third, firstCut, secondCut, thirdCut);
                break;
            }
            case 4:
                result.add(first, second, third, interior[3].position);
                break;
            default:
                break;
            }
            return result;
        }

        /// Appends one integration region, refining a cell that may hide an additional interface.
        void sampleCell(std::vector<SPHWallParticle>& particles, const WallField& field, const WallBox& box,
                        std::size_t ownerIndex, int depth)
        {
            std::array<WallVertex, 8> vertices;
            bool hasInterior = false;
            bool hasExterior = false;
            for (int corner = 0; corner < 8; ++corner)
            {
                vertices[corner].position = box.corner(corner);
                vertices[corner].distance = field.distanceAt(vertices[corner].position);
                hasInterior |= vertices[corner].distance < 0;
                hasExterior |= vertices[corner].distance > 0;
            }

            const Vec3 extent = box.maximum - box.minimum;
            const Vec3 center = box.minimum + 0.5 * extent;
            if (!hasInterior || !hasExterior)
            {
                Real lower{};
                Real upper{};
                field.signedDistanceBounds(lower, upper, box);
                if (lower >= 0)
                {
                    return;
                }
                if (upper <= 0)
                {
                    const Real volume = extent.x * extent.y * extent.z;
                    particles.emplace_back(center, field.surfaceNormal(center), volume, ownerIndex);
                    return;
                }
            }

            constexpr int k_maximumRefinementDepth = 4;
            const Real resolvedWidth = (hasInterior && hasExterior ? 1 : 0.5) * field.spacing();
            const Real maximumExtent = std::max({extent.x, extent.y, extent.z});
            constexpr Real k_refinementRoundoffFactor = 32 * std::numeric_limits<Real>::epsilon();
            const Real refinementRoundoff = k_refinementRoundoffFactor *
                std::max({field.spacing(), norm(box.minimum), norm(box.maximum)});
            if (depth < k_maximumRefinementDepth && maximumExtent > resolvedWidth + refinementRoundoff)
            {
                for (int corner = 0; corner < 8; ++corner)
                {
                    const Vec3 parentCorner = box.corner(corner);
                    WallBox child;
                    child.include(center);
                    child.include(parentCorner);
                    if (child.isValid())
                    {
                        sampleCell(particles, field, child, ownerIndex, depth + 1);
                    }
                }
                return;
            }

            // The same cube diagonal and face diagonals are used in every lattice cell.
            constexpr int k_tetrahedra[6][4]{
                {0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7},
                {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}
            };
            for (const auto& tetrahedron : k_tetrahedra)
            {
                const SolidIntegral solid = integrateSolidTetrahedron(
                    {vertices[tetrahedron[0]], vertices[tetrahedron[1]],
                     vertices[tetrahedron[2]], vertices[tetrahedron[3]]});
                if (solid.volume > 0)
                {
                    const Vec3 centroid = solid.firstMoment / solid.volume;
                    particles.emplace_back(centroid, field.surfaceNormal(centroid), solid.volume, ownerIndex);
                }
            }
        }
    } // namespace

    void SPHWallSampler::sample(SPHWallParticleStorage& particles, const GeometryStorage& geometries,
                                std::size_t geometryIndex, std::size_t ownerIndex, Real wallSpacing) const
    {
        if (!(wallSpacing > 0) || !isFinite(wallSpacing))
        {
            throw std::invalid_argument("SPH wall spacing must be finite and positive.");
        }

        const WallField field(geometries, geometryIndex);
        const WallBox bounds = field.physicalBounds();
        int first[3];
        int end[3];
        for (int axis = 0; axis < 3; ++axis)
        {
            // wallSpacing was validated as finite and positive before constructing the lattice.
            const Real lower = std::floor(bounds.minimum[axis] / wallSpacing);
            const Real upper = std::ceil(bounds.maximum[axis] / wallSpacing);
            if (!(lower >= std::numeric_limits<int>::min() && upper <= std::numeric_limits<int>::max()))
            {
                throw std::length_error("SPH wall lattice exceeds its supported index range.");
            }
            first[axis] = static_cast<int>(lower);
            end[axis] = static_cast<int>(upper);
        }

        std::vector<SPHWallParticle> sampledParticles;
        for (int z = first[2]; z < end[2]; ++z)
        {
            for (int y = first[1]; y < end[1]; ++y)
            {
                for (int x = first[0]; x < end[0]; ++x)
                {
                    const int indices[3]{x, y, z};
                    WallBox cell;
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        cell.minimum[axis] = std::max(bounds.minimum[axis], indices[axis] * wallSpacing);
                        cell.maximum[axis] = std::min(bounds.maximum[axis], (indices[axis] + 1) * wallSpacing);
                    }
                    if (cell.isValid())
                    {
                        sampleCell(sampledParticles, field, cell, ownerIndex, 0);
                    }
                }
            }
        }
        if (sampledParticles.empty())
        {
            throw std::invalid_argument("SPH wall geometry produced no solid-volume samples.");
        }
        if (!std::all_of(sampledParticles.begin(), sampledParticles.end(),
                         [](const SPHWallParticle& particle) { return particle.isValid(); }))
        {
            throw std::invalid_argument("SPH wall geometry produced an invalid solid-volume sample.");
        }
        if (sampledParticles.size() > std::numeric_limits<std::size_t>::max() - particles.size())
        {
            throw std::length_error("SPH wall particle count exceeds its supported range.");
        }

        particles.reserveHost(particles.size() + sampledParticles.size());
        for (const SPHWallParticle& particle : sampledParticles)
        {
            particles.add(particle);
        }
    }
} // namespace fundem