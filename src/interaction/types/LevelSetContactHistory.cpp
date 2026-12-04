/// @file LevelSetContactHistory.cpp
#include "LevelSetContactHistory.h"

#include "LevelSetContact.h"

namespace fundem
{
    void LevelSetContactHistory::setSlaveParticleIndex(int slaveParticleIndex) noexcept
    {
        slaveParticleIndex_ = slaveParticleIndex;
    }

    void LevelSetContactHistory::setTangentialSpringDeformation(const Vec3& tangentialSpringDeformation) noexcept
    {
        tangentialSpringDeformation_ = tangentialSpringDeformation;
    }

    void LevelSetContactHistory::capture(const LevelSetContact& contact) noexcept
    {
        slaveParticleIndex_ = contact.slaveParticleIndex();
        tangentialSpringDeformation_ = contact.tangentialSpringDeformation();
    }

    bool LevelSetContactHistory::tryRestore(LevelSetContact& contact) const noexcept
    {
        if (slaveParticleIndex_ < 0 || slaveParticleIndex_ != contact.slaveParticleIndex())
        {
            return false;
        }
        contact.setTangentialSpringDeformation(tangentialSpringDeformation_);
        return true;
    }
} // namespace fundem
