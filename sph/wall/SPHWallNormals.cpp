#include "sph/wall/SPHWallNormals.h"

#include "geometry/storage/GeometryStorage.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace fundem
{
    namespace
    {
        struct BoxBounds
        {
            Vec3 minimum;
            Vec3 maximum;
        };

        BoxBounds bounds(const SPHWallBox& box) noexcept
        {
            return {box.center - box.halfSize, box.center + box.halfSize};
        }

        bool contains(const Vec3& local, const Vec3& halfSize) noexcept
        {
            return std::abs(local.x) <= halfSize.x && std::abs(local.y) <= halfSize.y &&
                   std::abs(local.z) <= halfSize.z;
        }

        Vec3 closestBoxPoint(const Vec3& point, const Vec3& halfSize) noexcept
        {
            if (!contains(point, halfSize))
            {
                return {std::clamp(point.x, -halfSize.x, halfSize.x),
                        std::clamp(point.y, -halfSize.y, halfSize.y),
                        std::clamp(point.z, -halfSize.z, halfSize.z)};
            }

            // SPHinXsys keeps the first axis when the distances to two faces are exactly equal.
            int faceAxis = 0;
            Real clearance = halfSize.x - std::abs(point.x);
            for (int axis = 1; axis < 3; ++axis)
            {
                const Real distance = halfSize[axis] - std::abs(point[axis]);
                if (distance < clearance)
                {
                    clearance = distance;
                    faceAxis = axis;
                }
            }
            Vec3 closest = point;
            closest[faceAxis] = point[faceAxis] < 0 ? -halfSize[faceAxis] : halfSize[faceAxis];
            return closest;
        }

        Real horizontalArea(const BoxBounds& box) noexcept
        {
            return (box.maximum.x - box.minimum.x) * (box.maximum.y - box.minimum.y);
        }

        bool overlapsHorizontally(const BoxBounds& first, const BoxBounds& second, Real tolerance) noexcept
        {
            return std::min(first.maximum.x, second.maximum.x) - std::max(first.minimum.x, second.minimum.x) >
                       tolerance &&
                   std::min(first.maximum.y, second.maximum.y) - std::max(first.minimum.y, second.minimum.y) >
                       tolerance;
        }

        std::optional<SPHWallNormalShape> findEnclosure(const SPHWallBox& floor,
                                                        const std::array<BoxBounds, 4>& walls,
                                                        Real tolerance)
        {
            const auto floorBounds = bounds(floor);
            const Real top = walls.front().maximum.z;
            Vec3 innerMinimum = floorBounds.minimum;
            Vec3 innerMaximum = floorBounds.maximum;
            Real wallArea = 0;
            for (std::size_t index = 0; index < walls.size(); ++index)
            {
                const auto& wall = walls[index];
                if (std::abs(wall.maximum.z - top) > tolerance)
                {
                    return std::nullopt;
                }
                for (std::size_t other = 0; other < index; ++other)
                {
                    if (overlapsHorizontally(wall, walls[other], tolerance))
                    {
                        return std::nullopt;
                    }
                }
                wallArea += horizontalArea(wall);
                for (int axis = 0; axis < 2; ++axis)
                {
                    const int crossAxis = 1 - axis;
                    if (wall.minimum[crossAxis] < floor.center[crossAxis] &&
                        wall.maximum[crossAxis] > floor.center[crossAxis])
                    {
                        if (wall.maximum[axis] <= floor.center[axis])
                        {
                            innerMinimum[axis] = std::max(innerMinimum[axis], wall.maximum[axis]);
                        }
                        else if (wall.minimum[axis] >= floor.center[axis])
                        {
                            innerMaximum[axis] = std::min(innerMaximum[axis], wall.minimum[axis]);
                        }
                        else
                        {
                            return std::nullopt;
                        }
                    }
                }
            }

            const BoxBounds inner{innerMinimum, innerMaximum};
            for (int axis = 0; axis < 2; ++axis)
            {
                if (innerMinimum[axis] - floorBounds.minimum[axis] <= tolerance ||
                    floorBounds.maximum[axis] - innerMaximum[axis] <= tolerance ||
                    innerMaximum[axis] - innerMinimum[axis] <= tolerance)
                {
                    return std::nullopt;
                }
            }
            if (std::any_of(walls.begin(), walls.end(), [&](const BoxBounds& wall)
                { return overlapsHorizontally(wall, inner, tolerance); }))
            {
                return std::nullopt;
            }
            // Non-overlapping rectangles outside the opening must fill the entire ring.
            const Real areaTolerance = tolerance * 8 * (floor.halfSize.x + floor.halfSize.y);
            if (std::abs(horizontalArea(floorBounds) - horizontalArea(inner) - wallArea) > areaTolerance)
            {
                return std::nullopt;
            }

            SPHWallBox outer = floor;
            outer.center.z = 0.5 * (floorBounds.minimum.z + top);
            outer.halfSize.z = 0.5 * (top - floorBounds.minimum.z);
            SPHWallBox opening{0.5 * (innerMinimum + innerMaximum), 0.5 * (innerMaximum - innerMinimum)};
            // A box as tall as the outer shape, raised off the floor, gives the open top.
            opening.halfSize.z = outer.halfSize.z;
            opening.center.z = floorBounds.maximum.z + opening.halfSize.z;
            return SPHWallNormalShape{outer, opening};
        }
    } // namespace

    std::optional<SPHWallNormalShape> findSPHWallBox(const GeometryStorage& geometries, std::size_t geometryIndex)
    {
        const auto nodeCount = geometries.surfaceNodeCount(geometryIndex);
        if (nodeCount < 8)
        {
            return std::nullopt;
        }
        // The shape's surface nodes occupy one contiguous range in GeometryStorage.
        const auto* nodes = &geometries.surfaceNode(geometryIndex, 0);
        Vec3 minimum = nodes[0].localPosition();
        Vec3 maximum = minimum;
        for (std::size_t row = 1; row < nodeCount; ++row)
        {
            const auto& point = nodes[row].localPosition();
            minimum = componentMin(minimum, point);
            maximum = componentMax(maximum, point);
        }
        if (minimum.x >= maximum.x || minimum.y >= maximum.y || minimum.z >= maximum.z)
        {
            return std::nullopt;
        }

        SPHWallBox box{0.5 * (minimum + maximum), 0.5 * (maximum - minimum)};
        constexpr Real k_roundoff = 64 * std::numeric_limits<Real>::epsilon();
        const auto& geometry = geometries.geometry(geometryIndex);
        const auto tolerance = k_roundoff *
            std::max({norm(minimum), norm(maximum), norm(geometry.gridOrigin()), geometry.gridSpacing()});
        if (!std::isfinite(tolerance))
        {
            return std::nullopt;
        }
        for (std::size_t row = 0; row < nodeCount; ++row)
        {
            const auto& point = nodes[row].localPosition();
            const Vec3 offset = point - box.center;
            if (std::min({box.halfSize.x - std::abs(offset.x), box.halfSize.y - std::abs(offset.y),
                          box.halfSize.z - std::abs(offset.z)}) > tolerance)
            {
                return std::nullopt;
            }
        }

        // The surface mesh can be a sampling proxy. Only use the analytic box when its
        // signed distance also agrees with the LevelSet grid that defines the solid.
        const auto* distances = geometries.signedDistanceData(geometryIndex);
        const auto& counts = geometry.gridNodeCountsPerAxis();
        std::size_t row = 0;
        for (int z = 0; z < counts[2]; ++z)
        {
            for (int y = 0; y < counts[1]; ++y)
            {
                for (int x = 0; x < counts[0]; ++x, ++row)
                {
                    const Vec3 local = geometry.gridOrigin() +
                        geometry.gridSpacing() * Vec3{static_cast<Real>(x), static_cast<Real>(y), static_cast<Real>(z)}
                        - box.center;
                    const Vec3 offset{std::abs(local.x) - box.halfSize.x, std::abs(local.y) - box.halfSize.y,
                                      std::abs(local.z) - box.halfSize.z};
                    const Vec3 outside = componentMax(offset, Vec3{});
                    const Real inside = std::min(Real{0}, std::max({offset.x, offset.y, offset.z}));
                    if (std::abs(norm(outside) + inside - distances[row].value()) > tolerance)
                    {
                        return std::nullopt;
                    }
                }
            }
        }
        // Surface integration can leave a roundoff-sized offset from the box centroid.
        // Keep it from breaking an exact face tie in the analytic normal calculation.
        for (int axis = 0; axis < 3; ++axis)
        {
            if (std::abs(box.center[axis]) <= tolerance)
            {
                box.center[axis] = 0;
            }
        }
        return SPHWallNormalShape{box};
    }

    void connectSPHWallBoxes(std::vector<std::optional<SPHWallNormalShape>>& shapes,
                            const std::vector<WallMotion>& motions,
                            const std::vector<bool>& moving)
    {
        std::vector<std::optional<SPHWallBox>> fixedBoxes(shapes.size());
        for (std::size_t row = 0; row < shapes.size(); ++row)
        {
            const auto& q = motions[row].orientation;
            if (shapes[row] && !moving[row] && q.x == 0 && q.y == 0 && q.z == 0)
            {
                fixedBoxes[row] =
                    SPHWallBox{motions[row].position + shapes[row]->box.center, shapes[row]->box.halfSize};
            }
        }

        for (std::size_t row = 0; row < shapes.size(); ++row)
        {
            if (!fixedBoxes[row] || shapes[row]->opening)
            {
                continue;
            }
            const auto& floor = *fixedBoxes[row];
            const auto floorBounds = bounds(floor);
            constexpr Real k_toleranceScale = 64 * std::numeric_limits<Real>::epsilon();
            const Real tolerance = k_toleranceScale *
                std::max({Real{1}, norm(floor.center), norm(floor.halfSize)});
            std::array<BoxBounds, 4> walls{};
            std::array<std::size_t, 4> rows{};
            std::size_t wallCount = 0;
            for (std::size_t candidate = 0; candidate < fixedBoxes.size(); ++candidate)
            {
                if (candidate == row || !fixedBoxes[candidate] || shapes[candidate]->opening)
                {
                    continue;
                }
                const auto wall = bounds(*fixedBoxes[candidate]);
                if (std::abs(wall.minimum.z - floorBounds.maximum.z) > tolerance ||
                    wall.minimum.x < floorBounds.minimum.x - tolerance ||
                    wall.maximum.x > floorBounds.maximum.x + tolerance ||
                    wall.minimum.y < floorBounds.minimum.y - tolerance ||
                    wall.maximum.y > floorBounds.maximum.y + tolerance)
                {
                    continue;
                }
                if (wallCount == walls.size())
                {
                    ++wallCount;
                    break;
                }
                walls[wallCount] = wall;
                rows[wallCount++] = candidate;
            }
            if (wallCount == walls.size())
            {
                if (const auto enclosure = findEnclosure(floor, walls, tolerance))
                {
                    shapes[row] = enclosure;
                    for (const auto side : rows)
                    {
                        shapes[side] = enclosure;
                    }
                }
            }
        }
    }

    bool computeSPHBoxNormal(Vec3& normal, const SPHWallNormalShape& shape,
                             const WallMotion& motion, const Vec3& point) noexcept
    {
        Vec3 displacement;
        bool inside;
        if (shape.opening)
        {
            const Vec3 outerPoint = point - shape.box.center;
            const Vec3 innerPoint = point - shape.opening->center;
            const Vec3 outer = shape.box.center + closestBoxPoint(outerPoint, shape.box.halfSize) - point;
            const Vec3 inner = shape.opening->center + closestBoxPoint(innerPoint, shape.opening->halfSize) - point;
            // SPHinXsys compares distances to the two shapes and takes the later shape on a tie.
            displacement = norm(inner) <= norm(outer) ? inner : outer;
            inside = contains(outerPoint, shape.box.halfSize) && !contains(innerPoint, shape.opening->halfSize);
        }
        else
        {
            const Vec3 center = motion.position + rotateUnit(motion.orientation, shape.box.center);
            const Vec3 local = inverseRotateUnit(motion.orientation, point - center);
            displacement = center + rotateUnit(motion.orientation, closestBoxPoint(local, shape.box.halfSize)) -
                           point;
            inside = contains(local, shape.box.halfSize);
        }
        const Real distance = norm(displacement);
        if (!(distance >= std::numeric_limits<Real>::epsilon()))
        {
            return false;
        }
        normal = inverseRotateUnit(motion.orientation, displacement / (inside ? distance : -distance));
        return true;
    }
} // namespace fundem
