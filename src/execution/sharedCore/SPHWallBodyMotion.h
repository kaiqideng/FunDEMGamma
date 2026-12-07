/// @file SPHWallBodyMotion.h
#pragma once

#include "math/Quaternion.h"
#include "math/Vec3.h"

namespace fundem
{
    /// Owns the world kinematics of one rigid body that carries SPH wall particles.
    class SPHWallBodyMotion
    {
    public:
        Vec3 position{};                                ///< Center of mass in world coordinates [m].
        Quaternion orientation{Quaternion::identity()}; ///< Unit rotation from body-local to world coordinates.
        Vec3 velocity{};                                ///< Translational velocity in world coordinates [m/s].
        Vec3 angularVelocity{};                         ///< Angular velocity in world coordinates [rad/s].
        Vec3 acceleration{};                            ///< Translational acceleration in world coordinates [m/s²].
        Vec3 angularAcceleration{};                     ///< Angular acceleration in world coordinates [rad/s²].
    };
} // namespace fundem
