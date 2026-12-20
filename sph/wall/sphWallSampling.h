/// @file sphWallSampling.h
#pragma once

#include "math/Constants.h"
#include "math/Vec3.h"
#include "sph/SPHTypes.h"

#include <cstddef>
#include <vector>

namespace fundem
{
    class GeometryStorage;
    struct SPHWallNormalShape;

    /// Appends samples of a closed level set from the centers of a world lattice, in x-fastest order.
    /// @param[in,out] samples Receives the new samples if the shape can be sampled.
    /// @param geometries Storage owning the level-set shape.
    /// @param initialMotion Initial rigid-body pose used to map lattice centers to the local frame.
    /// @param wallLatticeOrigin World position of the corner of lattice cell zero [m].
    /// @param geometryIndex Index of the shape in storage.
    /// @param wallSampleSpacing Lattice cell edge length [m].
    /// @param ownerIndex Owner index recorded on the samples.
    /// @param moving Whether the wall follows moving-body kinematics.
    /// @param normalShape Optional analytic shape shared by the members of a wall enclosure.
    /// @param sphinxsysLatticeOrigin Padded SPHinXsys domain origin used for coincident lattice points [m].
    void sampleLevelSetWall(
        std::vector<WallSample>& samples,
        const GeometryStorage& geometries,
        const WallMotion& initialMotion,
        const Vec3& wallLatticeOrigin,
        int geometryIndex,
        Real wallSampleSpacing,
        std::size_t ownerIndex,
        bool moving,
        const SPHWallNormalShape* normalShape = nullptr,
        const Vec3* sphinxsysLatticeOrigin = nullptr);

    /// Maps a local wall sample to world coordinates using unit-quaternion rigid-body kinematics.
    /// @param[out] position Sample position [m].
    /// @param[out] normal Sample outward unit normal.
    /// @param[out] velocity Sample velocity [m/s].
    /// @param[out] acceleration Sample acceleration [m/s²].
    /// @param sample Body-local point and outward unit normal.
    /// @param motion Rigid-body world pose, velocities, and accelerations.
    void transformWallSample(
        Vec3& position,
        Vec3& normal,
        Vec3& velocity,
        Vec3& acceleration,
        const WallSample& sample,
        const WallMotion& motion) noexcept;
} // namespace fundem
