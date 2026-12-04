/// @file Contact.cpp
#include "Contact.h"

namespace fundem
{
    void Contact::setParticleIndices(int masterParticleIndex, int slaveParticleIndex) noexcept
    {
        masterParticleIndex_ = masterParticleIndex;
        slaveParticleIndex_ = slaveParticleIndex;
    }

    void Contact::setForce(const Vec3& force) noexcept
    {
        force_ = force;
    }

    void Contact::setPoint(const Vec3& point) noexcept
    {
        point_ = point;
    }

    void Contact::setNormal(const Vec3& normal) noexcept
    {
        normal_ = normal;
    }

    void Contact::setOverlap(Real overlap) noexcept
    {
        overlap_ = overlap;
    }

    void Contact::setEffectiveMass(Real effectiveMass) noexcept
    {
        effectiveMass_ = effectiveMass;
    }

    void Contact::setNormalForceMagnitude(Real normalForceMagnitude) noexcept
    {
        normalForceMagnitude_ = normalForceMagnitude;
    }

    void Contact::setNormalElasticEnergy(Real normalElasticEnergy) noexcept
    {
        normalElasticEnergy_ = normalElasticEnergy;
    }
} // namespace fundem
