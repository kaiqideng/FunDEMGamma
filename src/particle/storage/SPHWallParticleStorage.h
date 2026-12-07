/// @file SPHWallParticleStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "math/Quaternion.h"
#include "particle/types/SPHWallParticle.h"

#include <cstddef>

namespace fundem
{
    /// Stores wall volume samples and updates their world-frame state from a rigid owner.
    class SPHWallParticleStorage : public HostDeviceStorage<SPHWallParticle>
    {
    public:
        using HostDeviceStorage<SPHWallParticle>::HostDeviceStorage;

        /// Appends a valid wall particle to host storage.
        /// @param particle Solid volume sample to append.
        /// @return Index of the appended row.
        /// @throws std::invalid_argument if the particle fails isValid().
        std::size_t add(const SPHWallParticle& particle);

        /// Applies one rigid owner's world pose and motion to its wall volume points.
        /// @param ownerIndex Index identifying the rigid owner.
        /// @param position World position of the owner's local origin [m].
        /// @param orientation Unit quaternion from the owner's local frame to the world.
        /// @param linearVelocity World velocity at the owner's origin [m/s].
        /// @param angularVelocity World angular velocity [rad/s].
        /// @param linearAcceleration World acceleration at the owner's origin [m/s²].
        /// @param angularAcceleration World angular acceleration [rad/s²].
        void updateKinematics(std::size_t ownerIndex, const Vec3& position, const Quaternion& orientation,
                              const Vec3& linearVelocity, const Vec3& angularVelocity,
                              const Vec3& linearAcceleration, const Vec3& angularAcceleration);
    };
} // namespace fundem
