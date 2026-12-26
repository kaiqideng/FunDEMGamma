/// @file sphWallSampling.h
#pragma once

#include "math/Constants.h"
#include "math/Vec3.h"
#include "sph/SPHTypes.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace fundem
{
    class GeometryStorage;
    struct SPHWallNormalShape;

    /// Bounds all cells that can contain negative trilinear distance and checks geometry enclosure.
    void findWallInteriorBounds(
        Vec3& minimum, Vec3& maximum, const GeometryStorage& geometries, std::size_t geometryIndex);

    /// Appends samples of a closed level set from the centers of a world lattice, in x-fastest order.
    /// @param[in,out] samples Receives the new samples if the shape can be sampled.
    /// @param geometries Storage owning the level-set shape.
    /// @param initialMotion Initial rigid-body pose used to map lattice centers to the local frame.
    /// @param wallLatticeOrigin World position of the corner of lattice cell zero [m].
    /// @param localMinimum Lower corner of the precomputed local interior bounds [m].
    /// @param localMaximum Upper corner of the precomputed local interior bounds [m].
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
        const Vec3& localMinimum,
        const Vec3& localMaximum,
        int geometryIndex,
        Real wallSampleSpacing,
        std::size_t ownerIndex,
        bool moving,
        const SPHWallNormalShape* normalShape,
        const Vec3* sphinxsysLatticeOrigin = nullptr);

    /// Derive the interval mean from the poses. DEM velocities in the load callback are half a step behind.
    /// The caller advances a strictly positive interval. The first velocity is instantaneous.
    inline void computeWallIntervalMotion(
        WallMotion& current, const WallMotion& previous, Real duration, Real previousDuration) noexcept
    {
        current.linearVelocity_ = (current.position_ - previous.position_) / duration;
        Quaternion rotation = current.orientation_ * conjugate(previous.orientation_);
        if (rotation.w < 0)
        {
            rotation = -rotation;
        }
        const Vec3 axis{rotation.x, rotation.y, rotation.z};
        const Real sine = norm(axis);
        current.angularVelocity_ = sine > 0 ? axis * (2 * std::atan2(sine, rotation.w) / (sine * duration)) : Vec3{};

        // The midpoints are separated by two half intervals. Only the first previous duration is zero.
        const Real midpointSpacing = 0.5 * (previousDuration + duration);
        current.linearAcceleration_ = (current.linearVelocity_ - previous.linearVelocity_) / midpointSpacing;
        current.angularAcceleration_ = (current.angularVelocity_ - previous.angularVelocity_) / midpointSpacing;
    }

    /// Sample a pose at the acoustic start, keeping the mean velocities and accelerations of the interval.
    inline void interpolateWallPose(WallMotion& current, const WallMotion& previous, Real fraction) noexcept
    {
        current.position_ = lerp(previous.position_, current.position_, fraction);
        const auto& first = previous.orientation_;
        const auto& last = current.orientation_;
        if (first == last)
        {
            return;
        }
        const Quaternion aligned = dot(first, last) < 0 ? -last : last;
        const Quaternion interpolated = (1 - fraction) * first + fraction * aligned;
        // Unit endpoints in the same hemisphere have a nonzero convex combination.
        current.orientation_ = interpolated / std::sqrt(normSquared(interpolated));
    }

    /// Maps a local wall sample to world coordinates using unit-quaternion rigid-body kinematics.
    /// @param[out] position Sample position [m].
    /// @param[out] normal Sample outward unit normal.
    /// @param[out] velocity Sample velocity [m/s].
    /// @param[out] acceleration Sample acceleration [m/s²].
    /// @param sample Body-local point and outward unit normal.
    /// @param motion Rigid-body world pose, velocities, and accelerations.
    inline void transformWallSample(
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
