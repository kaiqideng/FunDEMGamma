/// @file SPHWallParticle.cpp
#include "particle/types/SPHWallParticle.h"

#include <cmath>
#include <limits>

namespace fundem
{
    SPHWallParticle::SPHWallParticle(const Vec3& localPosition, const Vec3& localNormal, Real volume,
                                     std::size_t ownerIndex) noexcept
        : localPosition_(localPosition), localNormal_(localNormal), position_(localPosition), normal_(localNormal),
          volume_(volume), ownerIndex_(ownerIndex)
    {
    }

    void SPHWallParticle::setKinematics(const Vec3& position, const Vec3& normal, const Vec3& velocity,
                                        const Vec3& acceleration) noexcept
    {
        position_ = position;
        normal_ = normal;
        velocity_ = velocity;
        acceleration_ = acceleration;
    }

    bool SPHWallParticle::isValid() const noexcept
    {
        constexpr Real k_normalSquaredTolerance = 64 * std::numeric_limits<Real>::epsilon();
        return isFinite(localPosition_) && isFinite(position_) && isFinite(velocity_) && isFinite(acceleration_) &&
               isFinite(localNormal_) && isFinite(normal_) &&
               std::abs(normSquared(localNormal_) - 1) <= k_normalSquaredTolerance &&
               std::abs(normSquared(normal_) - 1) <= k_normalSquaredTolerance &&
               isFinite(volume_) && volume_ > 0;
    }
} // namespace fundem
