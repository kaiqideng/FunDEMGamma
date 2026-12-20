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
            Vec3 minimum_;
            Vec3 maximum_;
        };

        BoxBounds bounds(const SPHWallBox& box) noexcept
        {
            return {box.center_ - box.halfSize_, box.center_ + box.halfSize_};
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
            return (box.maximum_.x - box.minimum_.x) * (box.maximum_.y - box.minimum_.y);
        }

        bool overlapsHorizontally(const BoxBounds& first, const BoxBounds& second, Real tolerance) noexcept
        {
            return std::min(first.maximum_.x, second.maximum_.x) - std::max(first.minimum_.x, second.minimum_.x) >
                       tolerance &&
                   std::min(first.maximum_.y, second.maximum_.y) - std::max(first.minimum_.y, second.minimum_.y) >
                       tolerance;
        }

        std::optional<SPHWallNormalShape> findEnclosure(const SPHWallBox& floor,
                                                        const std::array<BoxBounds, 4>& walls,
                                                        Real tolerance)
        {
            const auto floorBounds = bounds(floor);
            const Real top = walls.front().maximum_.z;
            Vec3 innerMinimum = floorBounds.minimum_;
            Vec3 innerMaximum = floorBounds.maximum_;
            Real wallArea = 0;
            for (std::size_t index = 0; index < walls.size(); ++index)
            {
                const auto& wall = walls[index];
                if (std::abs(wall.maximum_.z - top) > tolerance)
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
                    if (wall.minimum_[crossAxis] < floor.center_[crossAxis] &&
                        wall.maximum_[crossAxis] > floor.center_[crossAxis])
                    {
                        if (wall.maximum_[axis] <= floor.center_[axis])
                        {
                            innerMinimum[axis] = std::max(innerMinimum[axis], wall.maximum_[axis]);
                        }
                        else if (wall.minimum_[axis] >= floor.center_[axis])
                        {
                            innerMaximum[axis] = std::min(innerMaximum[axis], wall.minimum_[axis]);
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
                if (innerMinimum[axis] - floorBounds.minimum_[axis] <= tolerance ||
                    floorBounds.maximum_[axis] - innerMaximum[axis] <= tolerance ||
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
            const Real areaTolerance = tolerance * 8 * (floor.halfSize_.x + floor.halfSize_.y);
            if (std::abs(horizontalArea(floorBounds) - horizontalArea(inner) - wallArea) > areaTolerance)
            {
                return std::nullopt;
            }

            SPHWallBox outer = floor;
            outer.center_.z = 0.5 * (floorBounds.minimum_.z + top);
            outer.halfSize_.z = 0.5 * (top - floorBounds.minimum_.z);
            SPHWallBox opening{0.5 * (innerMinimum + innerMaximum), 0.5 * (innerMaximum - innerMinimum)};
            // A box as tall as the outer shape, raised off the floor, gives the open top.
            opening.halfSize_.z = outer.halfSize_.z;
            opening.center_.z = floorBounds.maximum_.z + opening.halfSize_.z;
            return SPHWallNormalShape{outer, opening};
        }
    } // namespace

    std::optional<SPHWallNormalShape> findSPHWallBox(const GeometryStorage& geometries, std::size_t geometryIndex)
    {
        const auto surfaceNodeCount = geometries.surfaceNodeCount(geometryIndex);
        if (surfaceNodeCount < 8)
        {
            return std::nullopt;
        }
        // The shape's surface nodes occupy one contiguous range in GeometryStorage.
        const auto* surfaceNodes = &geometries.surfaceNode(geometryIndex, 0);
        Vec3 minimum = surfaceNodes[0].localPosition();
        Vec3 maximum = minimum;
        for (std::size_t surfaceNodeIndex = 1; surfaceNodeIndex < surfaceNodeCount; ++surfaceNodeIndex)
        {
            const auto& point = surfaceNodes[surfaceNodeIndex].localPosition();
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
        for (std::size_t surfaceNodeIndex = 0; surfaceNodeIndex < surfaceNodeCount; ++surfaceNodeIndex)
        {
            const auto& point = surfaceNodes[surfaceNodeIndex].localPosition();
            const Vec3 positionFromBoxCenter = point - box.center_;
            if (std::min({box.halfSize_.x - std::abs(positionFromBoxCenter.x),
                          box.halfSize_.y - std::abs(positionFromBoxCenter.y),
                          box.halfSize_.z - std::abs(positionFromBoxCenter.z)}) > tolerance)
            {
                return std::nullopt;
            }
        }

        // The surface mesh can be a sampling proxy. Only use the analytic box when its
        // signed distance also agrees with the SDF grid that defines the solid.
        const auto* signedDistances = geometries.signedDistanceData(geometryIndex);
        const auto& sdfGridNodeCountsPerAxis = geometry.gridNodeCountsPerAxis();
        std::size_t sdfGridNodeIndex = 0;
        for (int z = 0; z < sdfGridNodeCountsPerAxis[2]; ++z)
        {
            for (int y = 0; y < sdfGridNodeCountsPerAxis[1]; ++y)
            {
                for (int x = 0; x < sdfGridNodeCountsPerAxis[0]; ++x, ++sdfGridNodeIndex)
                {
                    const Vec3 positionFromBoxCenter = geometry.gridOrigin() +
                        geometry.gridSpacing() * Vec3{static_cast<Real>(x), static_cast<Real>(y), static_cast<Real>(z)}
                        - box.center_;
                    const Vec3 distanceToBoxFaces{std::abs(positionFromBoxCenter.x) - box.halfSize_.x,
                                                  std::abs(positionFromBoxCenter.y) - box.halfSize_.y,
                                                  std::abs(positionFromBoxCenter.z) - box.halfSize_.z};
                    const Vec3 outside = componentMax(distanceToBoxFaces, Vec3{});
                    const Real inside =
                        std::min(Real{0}, std::max({distanceToBoxFaces.x, distanceToBoxFaces.y, distanceToBoxFaces.z}));
                    if (std::abs(norm(outside) + inside - signedDistances[sdfGridNodeIndex]) > tolerance)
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
            if (std::abs(box.center_[axis]) <= tolerance)
            {
                box.center_[axis] = 0;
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
            const auto& q = motions[row].orientation_;
            if (shapes[row] && !moving[row] && q.x == 0 && q.y == 0 && q.z == 0)
            {
                fixedBoxes[row] =
                    SPHWallBox{motions[row].position_ + shapes[row]->box_.center_, shapes[row]->box_.halfSize_};
            }
        }

        for (std::size_t row = 0; row < shapes.size(); ++row)
        {
            if (!fixedBoxes[row] || shapes[row]->opening_)
            {
                continue;
            }
            const auto& floor = *fixedBoxes[row];
            const auto floorBounds = bounds(floor);
            constexpr Real k_toleranceScale = 64 * std::numeric_limits<Real>::epsilon();
            const Real tolerance = k_toleranceScale *
                std::max({Real{1}, norm(floor.center_), norm(floor.halfSize_)});
            std::array<BoxBounds, 4> walls{};
            std::array<std::size_t, 4> rows{};
            std::size_t wallCount = 0;
            for (std::size_t candidate = 0; candidate < fixedBoxes.size(); ++candidate)
            {
                if (candidate == row || !fixedBoxes[candidate] || shapes[candidate]->opening_)
                {
                    continue;
                }
                const auto wall = bounds(*fixedBoxes[candidate]);
                if (std::abs(wall.minimum_.z - floorBounds.maximum_.z) > tolerance ||
                    wall.minimum_.x < floorBounds.minimum_.x - tolerance ||
                    wall.maximum_.x > floorBounds.maximum_.x + tolerance ||
                    wall.minimum_.y < floorBounds.minimum_.y - tolerance ||
                    wall.maximum_.y > floorBounds.maximum_.y + tolerance)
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
        if (shape.opening_)
        {
            const Vec3 outerPoint = point - shape.box_.center_;
            const Vec3 innerPoint = point - shape.opening_->center_;
            const Vec3 outer = shape.box_.center_ + closestBoxPoint(outerPoint, shape.box_.halfSize_) - point;
            const Vec3 inner = shape.opening_->center_ + closestBoxPoint(innerPoint, shape.opening_->halfSize_) - point;
            // SPHinXsys compares distances to the two shapes and takes the later shape on a tie.
            displacement = norm(inner) <= norm(outer) ? inner : outer;
            inside = contains(outerPoint, shape.box_.halfSize_) && !contains(innerPoint, shape.opening_->halfSize_);
        }
        else
        {
            const Vec3 center = motion.position_ + rotateUnit(motion.orientation_, shape.box_.center_);
            const Vec3 local = inverseRotateUnit(motion.orientation_, point - center);
            displacement = center + rotateUnit(motion.orientation_, closestBoxPoint(local, shape.box_.halfSize_)) -
                           point;
            inside = contains(local, shape.box_.halfSize_);
        }
        const Real distance = norm(displacement);
        if (!(distance >= std::numeric_limits<Real>::epsilon()))
        {
            return false;
        }
        normal = inverseRotateUnit(motion.orientation_, displacement / (inside ? distance : -distance));
        return true;
    }
} // namespace fundem
