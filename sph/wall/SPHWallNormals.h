#pragma once

#include "sph/SPHTypes.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace fundem
{
    class GeometryStorage;

    struct SPHWallBox
    {
        Vec3 center_;
        Vec3 halfSize_;
    };

    /// A box in body coordinates or a fixed rectangular enclosure in world coordinates.
    struct SPHWallNormalShape
    {
        SPHWallBox box_;
        std::optional<SPHWallBox> opening_{};
    };

    std::optional<SPHWallNormalShape> findSPHWallBox(const GeometryStorage& geometries, std::size_t geometryIndex);

    /// Assigns one outer-minus-inner shape to the members of each closed-bottom box enclosure.
    void connectSPHWallBoxes(std::vector<std::optional<SPHWallNormalShape>>& shapes,
                             const std::vector<WallMotion>& motions,
                             const std::vector<bool>& moving);

    /// Computes the SPHinXsys closest-point direction and expresses it in the wall owner's frame.
    bool computeSPHBoxNormal(Vec3& normal, const SPHWallNormalShape& shape,
                             const WallMotion& motion, const Vec3& point) noexcept;
} // namespace fundem
