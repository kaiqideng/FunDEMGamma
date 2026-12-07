/// @file SPHParticle.cpp
#include "particle/types/SPHParticle.h"

#include "math/Vec3.h"

namespace fundem
{
    SPHParticle::SPHParticle(const Vec3& position, const SPHParameters& parameters) noexcept
        : spacing_(parameters.spacing), smoothingLength_(parameters.smoothingLength),
          referenceDensity_(parameters.referenceDensity), soundSpeed_(parameters.soundSpeed),
          dynamicViscosity_(parameters.dynamicViscosity), density_(parameters.referenceDensity)
    {
        setPosition(position);
        setMass(parameters.particleMass());
    }

    bool SPHParticle::isValid() const noexcept
    {
        const SPHParameters parameters{spacing_, smoothingLength_, referenceDensity_, soundSpeed_, dynamicViscosity_};
        return PointMass::isValid() && inverseMass() > 0 && isFinite(mass()) && parameters.isValid() &&
               isFinite(density_) && density_ > 0 && isFinite(pressure_) && isFinite(densityRate_) &&
               isFinite(kernelGradientSum_);
    }
} // namespace fundem
