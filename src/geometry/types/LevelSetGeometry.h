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
    /// Fixed-size SDF grid, array offsets and centroidal mass properties for one shape.
    class LevelSetGeometry
    {
    public:
        /// Returns the first SDF grid node in the geometry frame [m].
        FUNDEM_MATH_HD constexpr const Vec3& gridOrigin() const noexcept
        {
            return sdfGridOrigin_;
        }
        /// Returns the SDF grid node counts along x, y and z.
        FUNDEM_MATH_HD constexpr const FixedArray<int, 3>& gridNodeCountsPerAxis() const noexcept
        {
            return sdfGridNodeCountsPerAxis_;
        }
        /// Returns the physical spacing between adjacent SDF grid nodes [m].
        FUNDEM_MATH_HD constexpr Real gridSpacing() const noexcept
        {
            return sdfGridSpacing_;
        }
        /// Returns the reciprocal SDF grid spacing [1/m].
        FUNDEM_MATH_HD constexpr Real inverseGridSpacing() const noexcept
        {
            return inverseSdfGridSpacing_;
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
            return surfaceNodeBoundingRadius_;
        }
        /// Returns the conservative radius used for contact candidate searches [m].
        FUNDEM_MATH_HD constexpr Real searchBoundingRadius() const noexcept
        {
            return searchBoundingRadius_;
        }
        /// Returns the radius enclosing all points in the finite SDF grid [m].
        FUNDEM_MATH_HD constexpr Real gridBoundingRadius() const noexcept
        {
            return sdfGridBoundingRadius_;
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

        /// Sets SDF grid dimensions and derives the reciprocal spacing and enclosing radius.
        /// @param sdfGridOrigin Local position of the first SDF grid node [m].
        /// @param sdfGridNodeCountsPerAxis Node counts along x, y and z.
        /// @param sdfGridSpacing Uniform spacing [m].
        void setGrid(const Vec3& sdfGridOrigin,
                     const FixedArray<int, 3>& sdfGridNodeCountsPerAxis,
                     Real sdfGridSpacing) noexcept;

        /// Sets the first element index in the signed-distance array.
        void setSignedDistanceOffset(int signedDistanceOffset) noexcept;

        /// Sets the first element index in the surface-node array.
        void setSurfaceNodeOffset(int surfaceNodeOffset) noexcept;

        /// Sets the first element index in the surface-triangle array.
        void setSurfaceTriangleOffset(int surfaceTriangleOffset) noexcept;

        /// Sets the radius enclosing the stored surface nodes.
        /// @param surfaceNodeBoundingRadius Largest distance from the local origin to a stored surface node [m].
        void setBoundingRadius(Real surfaceNodeBoundingRadius) noexcept;

        /// Sets the conservative broad-phase search radius.
        /// @param searchBoundingRadius Conservative radius for signed-distance and surface-node searches [m].
        void setSearchBoundingRadius(Real searchBoundingRadius) noexcept;

        /// Sets the derived swept search envelope. None clears the bounds and enclosing radius.
        /// @param envelopeBounds Closed radial minimum, radial maximum, axial minimum and axial maximum [m].
        /// @param envelopeAxis Local axis through the geometry origin, or None to disable the envelope.
        /// @param envelopeBoundingRadius Radius enclosing the envelope about the geometry origin [m].
        void setVerletEnvelope(const FixedArray<Real, 4>& envelopeBounds,
                               LevelSetVerletEnvelopeAxis envelopeAxis,
                               Real envelopeBoundingRadius) noexcept;

        /// Sets the derived sphere-center bounds, or an empty radial interval to disable the envelope.
        /// @param envelopeBounds Radial minimum, radial maximum, axial minimum and axial maximum [m].
        void setSphereContactEnvelopeBounds(const FixedArray<Real, 4>& envelopeBounds) noexcept;

        /// Sets the solid volume used to compute mass.
        /// @param volume Solid volume [m³].
        void setVolume(Real volume) noexcept;

        /// Sets the centroidal inertia tensor per unit density.
        /// @param unitDensityInertiaTensor Centroidal inertia tensor per unit density [m⁵].
        void setUnitDensityInertiaTensor(const Mat3& unitDensityInertiaTensor) noexcept;

        /// Checks SDF grid, offsets and radii. Volume and inertia must both be zero or both be physically valid.
        bool isValid() const noexcept;

    private:
        Vec3 sdfGridOrigin_{};                      ///< Local position of the first SDF grid node [m].
        FixedArray<int, 3> sdfGridNodeCountsPerAxis_{}; ///< SDF node counts along x, y and z.
        Real sdfGridSpacing_{};                     ///< Physical distance between adjacent SDF grid nodes [m].
        Real inverseSdfGridSpacing_{};              ///< Reciprocal uniform SDF grid spacing [1/m].
        int signedDistanceOffset_{};                ///< First signed-distance sample for this geometry.
        int surfaceNodeOffset_{};                   ///< First SurfaceNode element for this geometry.
        int surfaceTriangleOffset_{};               ///< First SurfaceTriangle element for this geometry.
        Real surfaceNodeBoundingRadius_{};          ///< Maximum surface-node radius [m].
        Real searchBoundingRadius_{};               ///< Conservative radius for broad-phase searches [m].
        Real sdfGridBoundingRadius_{};              ///< Farthest SDF grid corner radius [m].
        LevelSetVerletEnvelopeAxis verletEnvelopeAxis_{LevelSetVerletEnvelopeAxis::None}; ///< Swept search axis.
        FixedArray<Real, 4> verletEnvelopeBounds_{}; ///< Radial and axial minimum and maximum bounds [m].
        Real verletEnvelopeBoundingRadius_{};       ///< Radius enclosing the swept search envelope [m].
        /// Sphere-center radial and axial bounds [m].
        FixedArray<Real, 4> sphereContactEnvelopeBounds_{k_emptyLevelSetVerletEnvelopeBounds};
        Real volume_{};                             ///< Solid volume, or zero when unassigned [m³].
        Mat3 unitDensityInertiaTensor_{};           ///< Centroidal inertia per unit density [m⁵].

    public:
        inline static constexpr auto k_sdfGridOriginMember = &LevelSetGeometry::sdfGridOrigin_;
        using GridOriginField = MemberField<&k_sdfGridOriginMember>;
        inline static constexpr auto k_sdfGridNodeCountsPerAxisMember = &LevelSetGeometry::sdfGridNodeCountsPerAxis_;
        using GridNodeCountsPerAxisField = MemberField<&k_sdfGridNodeCountsPerAxisMember>;
        inline static constexpr auto k_sdfGridSpacingMember = &LevelSetGeometry::sdfGridSpacing_;
        using GridSpacingField = MemberField<&k_sdfGridSpacingMember>;
        inline static constexpr auto k_inverseSdfGridSpacingMember = &LevelSetGeometry::inverseSdfGridSpacing_;
        using InverseGridSpacingField = MemberField<&k_inverseSdfGridSpacingMember>;
        inline static constexpr auto k_signedDistanceOffsetMember = &LevelSetGeometry::signedDistanceOffset_;
        using SignedDistanceOffsetField = MemberField<&k_signedDistanceOffsetMember>;
        inline static constexpr auto k_surfaceNodeOffsetMember = &LevelSetGeometry::surfaceNodeOffset_;
        using SurfaceNodeOffsetField = MemberField<&k_surfaceNodeOffsetMember>;
        inline static constexpr auto k_surfaceTriangleOffsetMember = &LevelSetGeometry::surfaceTriangleOffset_;
        using SurfaceTriangleOffsetField = MemberField<&k_surfaceTriangleOffsetMember>;
        inline static constexpr auto k_boundingRadiusMember = &LevelSetGeometry::surfaceNodeBoundingRadius_;
        using BoundingRadiusField = MemberField<&k_boundingRadiusMember>;
        inline static constexpr auto k_searchBoundingRadiusMember = &LevelSetGeometry::searchBoundingRadius_;
        using SearchBoundingRadiusField = MemberField<&k_searchBoundingRadiusMember>;
        inline static constexpr auto k_sdfGridBoundingRadiusMember = &LevelSetGeometry::sdfGridBoundingRadius_;
        using GridBoundingRadiusField = MemberField<&k_sdfGridBoundingRadiusMember>;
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
