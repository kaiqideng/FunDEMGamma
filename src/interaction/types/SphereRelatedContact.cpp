/// @file SphereRelatedContact.cpp
#include "SphereRelatedContact.h"

namespace fundem
{
    void SphereRelatedContact::setTorque(const Vec3& torque) noexcept
    {
        torque_ = torque;
    }

    void SphereRelatedContact::setEffectiveRadius(Real effectiveRadius) noexcept
    {
        effectiveRadius_ = effectiveRadius;
    }

    void SphereRelatedContact::setSlidingElasticEnergy(Real slidingElasticEnergy) noexcept
    {
        slidingElasticEnergy_ = slidingElasticEnergy;
    }

    void SphereRelatedContact::setRollingElasticEnergy(Real rollingElasticEnergy) noexcept
    {
        rollingElasticEnergy_ = rollingElasticEnergy;
    }

    void SphereRelatedContact::setTorsionalElasticEnergy(Real torsionalElasticEnergy) noexcept
    {
        torsionalElasticEnergy_ = torsionalElasticEnergy;
    }

    void SphereRelatedContact::setSlidingSpringDeformation(const Vec3& slidingSpringDeformation) noexcept
    {
        slidingSpringDeformation_ = slidingSpringDeformation;
    }

    void SphereRelatedContact::setRollingSpringDeformation(const Vec3& rollingSpringDeformation) noexcept
    {
        rollingSpringDeformation_ = rollingSpringDeformation;
    }

    void SphereRelatedContact::setTorsionalSpringDeformation(const Vec3& torsionalSpringDeformation) noexcept
    {
        torsionalSpringDeformation_ = torsionalSpringDeformation;
    }
} // namespace fundem
