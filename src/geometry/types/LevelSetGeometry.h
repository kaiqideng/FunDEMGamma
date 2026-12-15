/// @file LevelSetGeometry.h
#pragma once

#include "data/DeviceLayout.h"
#include "geometry/types/LevelSetVerletEnvelope.h"
#include "math/Constants.h"
#include "math/FixedArray.h"
#include "math/Mat3.h"
#include "math/Vec3.h"

namespace fundem
{
    /// Fixed-size grid, array offsets and centroidal mass properties for one shape.
    class LevelSetGeometry
    {
    public:
        /// Returns the first grid node in the geometry frame [m].
        FUNDEM_MATH_HD constexpr const Vec3& gridOrigin() const noexcept
        {
            return gridOrigin_;
        }
        /// Returns the grid node counts along x, y and z.
        FUNDEM_MATH_HD constexpr const FixedArray<int, 3>& gridNodeCountsPerAxis() const noexcept
        {
            return gridNodeCountsPerAxis_;
        }
        /// Returns the physical spacing between adjacent grid nodes [m].
        FUNDEM_MATH_HD constexpr Real gridSpacing() const noexcept
        {
            return gridSpacing_;
        }
        /// Returns the reciprocal grid spacing [1/m].
        FUNDEM_MATH_HD constexpr Real inverseGridSpacing() const noexcept
        {
            return inverseGridSpacing_;
        }
        /// Returns the first sample row in the packed signed-distance table.
        FUNDEM_MATH_HD constexpr int signedDistanceOffset() const noexcept
        {
            return signedDistanceOffset_;
        }
        /// Returns the first node row in the packed surface-node table.
        FUNDEM_MATH_HD constexpr int surfaceNodeOffset() const noexcept
        {
            return surfaceNodeOffset_;
        }
        /// Returns the first triangle row in the packed surface-triangle table.
        FUNDEM_MATH_HD constexpr int surfaceTriangleOffset() const noexcept
        {
            return surfaceTriangleOffset_;
        }
        /// Returns the maximum distance from the local origin to any stored surface node [m].
        FUNDEM_MATH_HD constexpr Real boundingRadius() const noexcept
        {
            return boundingRadius_;
        }
        /// Returns the conservative radius used for contact candidate searches [m].
        FUNDEM_MATH_HD constexpr Real searchBoundingRadius() const noexcept
        {
            return searchBoundingRadius_;
        }
        /// Returns the radius enclosing all points in the finite SDF grid [m].
        FUNDEM_MATH_HD constexpr Real gridBoundingRadius() const noexcept
        {
            return gridBoundingRadius_;
        }
        /// Returns the local axis of the swept search envelope, or None if unavailable.
        FUNDEM_MATH_HD constexpr LevelSetVerletEnvelopeAxis verletEnvelopeAxis() const noexcept
        {
            return verletEnvelopeAxis_;
        }
        /// Returns the closed radial minimum, radial maximum, axial minimum and axial maximum [m].
        FUNDEM_MATH_HD constexpr const FixedArray<Real, 4>& verletEnvelopeBounds() const noexcept
        {
            return verletEnvelopeBounds_;
        }
        /// Returns the radius of a sphere enclosing the swept search envelope about the local origin [m].
        FUNDEM_MATH_HD constexpr Real verletEnvelopeBoundingRadius() const noexcept
        {
            return verletEnvelopeBoundingRadius_;
        }
        /// Returns the closed radial and axial sphere-center bounds [m].
        FUNDEM_MATH_HD constexpr const FixedArray<Real, 4>& sphereContactEnvelopeBounds() const noexcept
        {
            return sphereContactEnvelopeBounds_;
        }
        /// Returns whether a sphere-center envelope is available for the configured maximum sphere radius.
        FUNDEM_MATH_HD constexpr bool hasSphereContactEnvelope() const noexcept
        {
            return sphereContactEnvelopeBounds_[0] <= sphereContactEnvelopeBounds_[1];
        }
        /// Returns the solid volume, or zero when mass properties are unassigned [m³].
        FUNDEM_MATH_HD constexpr Real volume() const noexcept
        {
            return volume_;
        }
        /// Returns the body-frame centroidal inertia tensor per unit density [m⁵].
        FUNDEM_MATH_HD constexpr const Mat3& unitDensityInertiaTensor() const noexcept
        {
            return unitDensityInertiaTensor_;
        }

        /// Sets grid dimensions and derives the reciprocal spacing and enclosing radius.
        /// @param gridOrigin Local position of the first node [m].
        /// @param gridNodeCountsPerAxis Node counts along x, y and z.
        /// @param gridSpacing Uniform spacing [m].
        void setGrid(const Vec3& gridOrigin, const FixedArray<int, 3>& gridNodeCountsPerAxis, Real gridSpacing) noexcept;

        /// Sets the first element index in the signed-distance array.
        void setSignedDistanceOffset(int signedDistanceOffset) noexcept;

        /// Sets the first element index in the surface-node array.
        void setSurfaceNodeOffset(int surfaceNodeOffset) noexcept;

        /// Sets the first element index in the surface-triangle array.
        void setSurfaceTriangleOffset(int surfaceTriangleOffset) noexcept;

        /// Sets the radius enclosing the stored surface nodes.
        /// @param boundingRadius Largest distance from the local origin to a stored surface node [m].
        void setBoundingRadius(Real boundingRadius) noexcept;

        /// Sets the conservative broad-phase search radius.
        /// @param searchBoundingRadius Conservative radius for signed-distance and surface-node searches [m].
        void setSearchBoundingRadius(Real searchBoundingRadius) noexcept;

        /// Sets the derived swept search envelope. None clears the bounds and enclosing radius.
        /// @param bounds Closed radial minimum, radial maximum, axial minimum and axial maximum [m].
        /// @param axis Local axis through the geometry origin, or None to disable the envelope.
        /// @param boundingRadius Radius enclosing the envelope about the geometry origin [m].
        void setVerletEnvelope(
            const FixedArray<Real, 4>& bounds, LevelSetVerletEnvelopeAxis axis, Real boundingRadius) noexcept;

        /// Sets the derived sphere-center bounds, or an empty radial interval to disable the envelope.
        /// @param bounds Radial minimum, radial maximum, axial minimum and axial maximum [m].
        void setSphereContactEnvelopeBounds(const FixedArray<Real, 4>& bounds) noexcept;

        /// Sets the solid volume used to compute mass.
        /// @param volume Solid volume [m³].
        void setVolume(Real volume) noexcept;

        /// Sets the centroidal inertia tensor per unit density.
        /// @param unitDensityInertiaTensor Centroidal inertia tensor per unit density [m⁵].
        void setUnitDensityInertiaTensor(const Mat3& unitDensityInertiaTensor) noexcept;

        /// Checks grid, offsets and radii. Volume and inertia must both be zero or both be physically valid.
        bool isValid() const noexcept;

    private:
        Vec3 gridOrigin_{};                         ///< Local position of the first grid node [m].
        FixedArray<int, 3> gridNodeCountsPerAxis_{}; ///< grid Node counts along x, y and z.
        Real gridSpacing_{};                        ///< Physical distance between adjacent grid nodes [m].
        Real inverseGridSpacing_{};                 ///< Reciprocal uniform grid spacing [1/m].
        int signedDistanceOffset_{};                ///< First SignedDistance element for this geometry.
        int surfaceNodeOffset_{};                   ///< First SurfaceNode element for this geometry.
        int surfaceTriangleOffset_{};               ///< First SurfaceTriangle element for this geometry.
        Real boundingRadius_{};                     ///< Maximum surface-node distance about the local origin [m].
        Real searchBoundingRadius_{};               ///< Conservative radius for broad-phase searches [m].
        Real gridBoundingRadius_{};                 ///< Farthest grid corner distance about the local origin [m].
        LevelSetVerletEnvelopeAxis verletEnvelopeAxis_{LevelSetVerletEnvelopeAxis::None}; ///< Swept search axis.
        FixedArray<Real, 4> verletEnvelopeBounds_{}; ///< Radial and axial minimum and maximum bounds [m].
        Real verletEnvelopeBoundingRadius_{};        ///< Radius enclosing the swept search envelope [m].
        /// Sphere-center radial and axial bounds [m].
        FixedArray<Real, 4> sphereContactEnvelopeBounds_{k_emptyLevelSetVerletEnvelopeBounds};
        Real volume_{};                             ///< Solid volume, or zero when unassigned [m³].
        Mat3 unitDensityInertiaTensor_{};           ///< Centroidal inertia per unit density [m⁵].

    public:
        inline static constexpr auto k_gridOriginMember = &LevelSetGeometry::gridOrigin_;
        using GridOriginField = MemberField<&k_gridOriginMember>;
        inline static constexpr auto k_gridNodeCountsPerAxisMember = &LevelSetGeometry::gridNodeCountsPerAxis_;
        using GridNodeCountsPerAxisField = MemberField<&k_gridNodeCountsPerAxisMember>;
        inline static constexpr auto k_gridSpacingMember = &LevelSetGeometry::gridSpacing_;
        using GridSpacingField = MemberField<&k_gridSpacingMember>;
        inline static constexpr auto k_inverseGridSpacingMember = &LevelSetGeometry::inverseGridSpacing_;
        using InverseGridSpacingField = MemberField<&k_inverseGridSpacingMember>;
        inline static constexpr auto k_signedDistanceOffsetMember = &LevelSetGeometry::signedDistanceOffset_;
        using SignedDistanceOffsetField = MemberField<&k_signedDistanceOffsetMember>;
        inline static constexpr auto k_surfaceNodeOffsetMember = &LevelSetGeometry::surfaceNodeOffset_;
        using SurfaceNodeOffsetField = MemberField<&k_surfaceNodeOffsetMember>;
        inline static constexpr auto k_surfaceTriangleOffsetMember = &LevelSetGeometry::surfaceTriangleOffset_;
        using SurfaceTriangleOffsetField = MemberField<&k_surfaceTriangleOffsetMember>;
        inline static constexpr auto k_boundingRadiusMember = &LevelSetGeometry::boundingRadius_;
        using BoundingRadiusField = MemberField<&k_boundingRadiusMember>;
        inline static constexpr auto k_searchBoundingRadiusMember = &LevelSetGeometry::searchBoundingRadius_;
        using SearchBoundingRadiusField = MemberField<&k_searchBoundingRadiusMember>;
        inline static constexpr auto k_gridBoundingRadiusMember = &LevelSetGeometry::gridBoundingRadius_;
        using GridBoundingRadiusField = MemberField<&k_gridBoundingRadiusMember>;
        inline static constexpr auto k_verletEnvelopeAxisMember = &LevelSetGeometry::verletEnvelopeAxis_;
        using VerletEnvelopeAxisField = MemberField<&k_verletEnvelopeAxisMember>;
        inline static constexpr auto k_verletEnvelopeBoundsMember = &LevelSetGeometry::verletEnvelopeBounds_;
        using VerletEnvelopeBoundsField = MemberField<&k_verletEnvelopeBoundsMember>;
        inline static constexpr auto k_verletEnvelopeBoundingRadiusMember =
            &LevelSetGeometry::verletEnvelopeBoundingRadius_;
        using VerletEnvelopeBoundingRadiusField = MemberField<&k_verletEnvelopeBoundingRadiusMember>;
        inline static constexpr auto k_sphereContactEnvelopeBoundsMember =
            &LevelSetGeometry::sphereContactEnvelopeBounds_;
        using SphereContactEnvelopeBoundsField = MemberField<&k_sphereContactEnvelopeBoundsMember>;
        inline static constexpr auto k_volumeMember = &LevelSetGeometry::volume_;
        using VolumeField = MemberField<&k_volumeMember>;
        inline static constexpr auto k_unitDensityInertiaTensorMember = &LevelSetGeometry::unitDensityInertiaTensor_;
        using UnitDensityInertiaTensorField = MemberField<&k_unitDensityInertiaTensorMember>;

        using Layout = DeviceLayout<GridOriginField, GridNodeCountsPerAxisField, GridSpacingField,
                                    InverseGridSpacingField, SignedDistanceOffsetField, SurfaceNodeOffsetField, SurfaceTriangleOffsetField,
                                    BoundingRadiusField, SearchBoundingRadiusField, GridBoundingRadiusField,
                                    VerletEnvelopeAxisField, VerletEnvelopeBoundsField,
                                    VerletEnvelopeBoundingRadiusField, SphereContactEnvelopeBoundsField,
                                    VolumeField, UnitDensityInertiaTensorField>;
    };
} // namespace fundem
