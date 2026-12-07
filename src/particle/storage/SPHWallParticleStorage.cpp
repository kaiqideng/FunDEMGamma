/// @file SPHWallParticleStorage.cpp
#include "particle/storage/SPHWallParticleStorage.h"

#include <stdexcept>

namespace fundem
{
    std::size_t SPHWallParticleStorage::add(const SPHWallParticle& particle)
    {
        if (!particle.isValid())
        {
            throw std::invalid_argument("Invalid SPH wall particle.");
        }
        return HostDeviceStorage<SPHWallParticle>::add(particle);
    }

    void SPHWallParticleStorage::updateKinematics(std::size_t ownerIndex, const Vec3& position,
                                                   const Quaternion& orientation, const Vec3& linearVelocity,
                                                   const Vec3& angularVelocity, const Vec3& linearAcceleration,
                                                   const Vec3& angularAcceleration)
    {
        for (std::size_t particleIndex = 0; particleIndex < size(); ++particleIndex)
        {
            SPHWallParticle& particle = host(particleIndex);
            if (particle.ownerIndex() != ownerIndex)
            {
                continue;
            }

            const Vec3 offset = rotateUnit(orientation, particle.localPosition());
            const Vec3 rotationalVelocity = cross(angularVelocity, offset);
            particle.setKinematics(position + offset, rotateUnit(orientation, particle.localNormal()),
                                   linearVelocity + rotationalVelocity,
                                   linearAcceleration + cross(angularAcceleration, offset) +
                                   cross(angularVelocity, rotationalVelocity));
        }
#if FUNDEMGAMMA_HAS_CUDA
        invalidateDeviceRows();
#endif
    }
} // namespace fundem
