/// @file boxWallBand.h
#pragma once

#include "geometry/types/myLevelsetGeometry.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace fundem::example
{
    /// Fixed solid band around a physical box surface.
    class BoxWallBand final : public myLevelsetGeometry
    {
    public:
        /// Sets the physical surface and the side occupied by the solid band.
        /// @param dimensions Full physical box dimensions [m].
        /// @param cavity Whether the solid band lies outside the physical box.
        /// @param depth Positive thickness of the solid band [m].
        BoxWallBand(const Vec3& dimensions, bool cavity, Real depth)
            : dimensions_(dimensions), solidSide_(cavity ? -1 : 1), depth_(depth)
        {
        }

    private:
        /// Keeps the original local frame and assigns zero mass properties.
        bool isFixedByDefault() const noexcept override
        {
            return true;
        }

        /// Bounds the physical surface. A cavity needs grid padding that extends beyond the band.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override
        {
            maximum = 0.5 * dimensions_;
            minimum = -maximum;
        }

        /// Evaluates the signed distance with negative values between the physical face and the band limit.
        Real evaluateSignedDistance(const Vec3& position) const override
        {
            const Vec3 halfDimensions = 0.5 * dimensions_;
            const Vec3 offsets{
                std::abs(position.x) - halfDimensions.x,
                std::abs(position.y) - halfDimensions.y,
                std::abs(position.z) - halfDimensions.z
            };
            const Vec3 outside = componentMax(offsets, Vec3::zero());
            const Real inside = std::min(Real{0}, std::max({offsets.x, offsets.y, offsets.z}));
            const Real physicalDistance = solidSide_ * (std::hypot(outside.x, outside.y, outside.z) + inside);
            return std::max(physicalDistance, -physicalDistance - depth_);
        }

        /// Samples the six physical faces with winding oriented toward the fluid side.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real) const override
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
            const int secondVertex = solidSide_ < 0 ? 2 : 1;
            const int thirdVertex = 3 - secondVertex;
            for (const auto& face : k_faces)
            {
                SurfaceTriangle triangle;
                const SurfaceTriangle::NodeIndices indices{face[0], face[secondVertex], face[thirdVertex]};
                triangle.setNodeIndices(indices);
                triangles.push_back(triangle);
            }
        }

        Vec3 dimensions_; ///< Full physical box dimensions [m].
        Real solidSide_;  ///< Sign applied to the ordinary box distance to identify the solid side.
        Real depth_;      ///< Solid band thickness [m].
    };
} // namespace fundem::example
