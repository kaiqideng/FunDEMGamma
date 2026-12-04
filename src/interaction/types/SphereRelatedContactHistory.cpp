/// @file SphereRelatedContactHistory.cpp
#include "SphereRelatedContactHistory.h"

#include "SphereRelatedContact.h"

namespace fundem
{
    void SphereRelatedContactHistory::setSlaveParticleIndex(int slaveParticleIndex) noexcept
    {
        slaveParticleIndex_ = slaveParticleIndex;
    }

    void SphereRelatedContactHistory::setSlidingSpringDeformation(const Vec3& slidingSpringDeformation) noexcept
    {
        slidingSpringDeformation_ = slidingSpringDeformation;
    }

    void SphereRelatedContactHistory::setRollingSpringDeformation(const Vec3& rollingSpringDeformation) noexcept
    {
        rollingSpringDeformation_ = rollingSpringDeformation;
    }

    void SphereRelatedContactHistory::setTorsionalSpringDeformation(const Vec3& torsionalSpringDeformation) noexcept
    {
        torsionalSpringDeformation_ = torsionalSpringDeformation;
    }

    void SphereRelatedContactHistory::setNormal(const Vec3& normal) noexcept
    {
        normal_ = normal;
    }

    void SphereRelatedContactHistory::capture(const SphereRelatedContact& contact) noexcept
    {
        slaveParticleIndex_ = contact.slaveParticleIndex();
        slidingSpringDeformation_ = contact.slidingSpringDeformation();
        rollingSpringDeformation_ = contact.rollingSpringDeformation();
        torsionalSpringDeformation_ = contact.torsionalSpringDeformation();
        normal_ = contact.normal();
    }

    bool SphereRelatedContactHistory::tryRestore(SphereRelatedContact& contact) const noexcept
    {
        if (slaveParticleIndex_ < 0 || slaveParticleIndex_ != contact.slaveParticleIndex())
        {
            return false;
        }
        contact.setSlidingSpringDeformation(slidingSpringDeformation_);
        contact.setRollingSpringDeformation(rollingSpringDeformation_);
        const Real signedTorsionalDeformation = dot(torsionalSpringDeformation_, normal_);
        contact.setTorsionalSpringDeformation(signedTorsionalDeformation * contact.normal());
        return true;
    }
} // namespace fundem
