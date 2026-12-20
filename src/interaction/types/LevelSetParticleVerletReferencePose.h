/// @file LevelSetParticleVerletReferencePose.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"

namespace fundem
{
    /// Captures a particle pose at the time a Verlet candidate table was built.
    class LevelSetParticleVerletReferencePose
    {
    public:
        Vec3 position_{};          ///< World-space position at rebuild [m].
        Quaternion orientation_{}; ///< Local-to-world orientation at rebuild.

        inline static constexpr auto k_positionMember = &LevelSetParticleVerletReferencePose::position_;
        using PositionField = MemberField<&k_positionMember>;
        inline static constexpr auto k_orientationMember = &LevelSetParticleVerletReferencePose::orientation_;
        using OrientationField = MemberField<&k_orientationMember>;
        using Layout = DeviceLayout<PositionField, OrientationField>;
    };
} // namespace fundem
