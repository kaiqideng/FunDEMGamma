/// @file GeometryInput.h
#pragma once

#include "geometry/types/LevelSetVerletEnvelope.h"
#include "geometry/types/SignedDistance.h"
#include "geometry/types/SurfaceNode.h"
#include "geometry/types/SurfaceTriangle.h"
#include "math/Constants.h"
#include "math/FixedArray.h"
#include "math/Mat3.h"
#include "math/Vec3.h"

#include <vector>

namespace fundem
{
    /// Owns the host data for one shape. GeometryStorage::add validates the assembled input.
    /// Borrowed grid and surface elements are valid until their table is replaced or this input is destroyed.
    class GeometryInput
    {
    public:
        /// Returns the first grid node in the geometry frame [m].
        const Vec3& gridOrigin() const noexcept;
        /// Returns the grid node counts along x, y and z.
        const FixedArray<int, 3>& gridNodeCountsPerAxis() const noexcept;
        /// Returns the physical spacing between adjacent grid nodes [m].
        Real gridSpacing() const noexcept;
        /// Returns the requested geometry-local axis for the swept search envelope.
        LevelSetVerletEnvelopeAxis verletEnvelopeAxis() const noexcept;
        /// Returns the solid volume used to compute particle mass [m³].
        Real volume() const noexcept;
        /// Returns the body-frame centroidal inertia tensor per unit density [m⁵].
        const Mat3& unitDensityInertiaTensor() const noexcept;
        /// Borrows the signed-distance samples in grid order.
        const std::vector<SignedDistance>& signedDistances() const noexcept;
        /// Borrows the sampling nodes in the geometry frame.
        const std::vector<SurfaceNode>& surfaceNodes() const noexcept;
        /// Borrows the triangle connectivity in local node indices.
        const std::vector<SurfaceTriangle>& surfaceTriangles() const noexcept;

        /// Sets the uniform grid used by the signed-distance samples.
        /// @param gridOrigin Local position of the first node [m].
        /// @param gridNodeCountsPerAxis Number of grid nodes along x, y and z.
        /// @param gridSpacing Physical distance between adjacent nodes [m].
        void setGrid(const Vec3& gridOrigin, const FixedArray<int, 3>& gridNodeCountsPerAxis, Real gridSpacing) noexcept;

        /// Requests a swept search envelope through the geometry's origin, or disables it with None.
        void setVerletEnvelopeAxis(LevelSetVerletEnvelopeAxis axis) noexcept;

        /// Sets the solid volume used to compute mass.
        /// @param volume Solid volume [m³].
        void setVolume(Real volume) noexcept;
        /// Sets the centroidal inertia tensor per unit density.
        /// @param unitDensityInertiaTensor Centroidal inertia tensor per unit density [m⁵].
        void setUnitDensityInertiaTensor(const Mat3& unitDensityInertiaTensor) noexcept;

        /// Replaces the grid samples in their supplied grid order.
        void setSignedDistances(std::vector<SignedDistance> signedDistances) noexcept;
        /// Replaces the surface nodes in the shape's local frame.
        void setSurfaceNodes(std::vector<SurfaceNode> surfaceNodes) noexcept;
        /// Replaces the triangles referencing this shape's local surface nodes.
        void setSurfaceTriangles(std::vector<SurfaceTriangle> surfaceTriangles) noexcept;

    private:
        Vec3 gridOrigin_{};                               ///< Local position of the first grid node [m].
        FixedArray<int, 3> gridNodeCountsPerAxis_{};       ///< Node counts along x, y and z.
        Real gridSpacing_{};                              ///< Uniform grid spacing [m].
        LevelSetVerletEnvelopeAxis verletEnvelopeAxis_{LevelSetVerletEnvelopeAxis::None}; ///< Swept search axis.
        Real volume_{};                                   ///< Solid volume [m³].
        Mat3 unitDensityInertiaTensor_{};                 ///< Centroidal inertia per unit density [m⁵].
        std::vector<SignedDistance> signedDistances_{};   ///< One signed distance per grid node.
        std::vector<SurfaceNode> surfaceNodes_{};         ///< Local surface sampling points and their areas.
        std::vector<SurfaceTriangle> surfaceTriangles_{}; ///< Ordered connectivity using local node indices.
    };
} // namespace fundem
