/// @file BondMaterial.cpp
#include "BondMaterial.h"

#include "math/Constants.h"

#include <cmath>
#include <limits>

namespace fundem
{
    void BondMaterial::setFractureEnabled(bool enabled) noexcept
    {
        if (!enabled)
        {
            fractureMode_ = FractureMode::Disabled;
        }
        else if (fractureMode_ == FractureMode::Disabled)
        {
            fractureMode_ = FractureMode::FractureOnly;
        }
    }

    void BondMaterial::setStiffnessSofteningEnabled(bool enabled) noexcept
    {
        if (isFractureEnabled())
        {
            fractureMode_ = enabled ? FractureMode::StiffnessSoftening : FractureMode::FractureOnly;
        }
    }

    bool BondMaterial::isValid() const noexcept
    {
        return isFinite(youngModulus_) && youngModulus_ > 0 && poissonRatio_ > -1 && poissonRatio_ < 0.5 &&
            isFiniteNonnegative(cohesion_) && isFiniteNonnegative(tensileStrength_) &&
            (!isFractureEnabled() || (tensileStrength_ > 0 && cohesion_ > 0)) &&
            isFiniteNonnegative(internalFrictionCoefficient_) &&
            isFiniteNonnegative(modeICriticalEnergy_) && isFiniteNonnegative(modeIICriticalEnergy_) &&
            isFinite(modeMixityExponent_) && modeMixityExponent_ > 0 &&
            (fractureMode_ == FractureMode::Disabled || isFractureEnabled());
    }

    void BondMaterial::setYoungModulus(Real youngModulus) noexcept
    {
        youngModulus_ = youngModulus;
    }

    void BondMaterial::setPoissonRatio(Real poissonRatio) noexcept
    {
        poissonRatio_ = poissonRatio;
    }

    void BondMaterial::setCohesion(Real cohesion) noexcept
    {
        cohesion_ = cohesion;
    }

    void BondMaterial::setTensileStrength(Real tensileStrength) noexcept
    {
        tensileStrength_ = tensileStrength;
    }

    Real BondMaterial::internalFrictionAngle() const noexcept
    {
        return std::atan(internalFrictionCoefficient_);
    }

    void BondMaterial::setInternalFrictionCoefficient(Real internalFrictionCoefficient) noexcept
    {
        internalFrictionCoefficient_ = internalFrictionCoefficient;
    }

    void BondMaterial::setInternalFrictionAngle(Real internalFrictionAngle) noexcept
    {
        internalFrictionCoefficient_ = internalFrictionAngle >= 0 && internalFrictionAngle < k_halfPi
            ? std::tan(internalFrictionAngle)
            : std::numeric_limits<Real>::quiet_NaN();
    }

    void BondMaterial::setModeICriticalEnergy(Real modeICriticalEnergy) noexcept
    {
        modeICriticalEnergy_ = modeICriticalEnergy;
    }

    void BondMaterial::setModeIICriticalEnergy(Real modeIICriticalEnergy) noexcept
    {
        modeIICriticalEnergy_ = modeIICriticalEnergy;
    }

    void BondMaterial::setModeMixityExponent(Real modeMixityExponent) noexcept
    {
        modeMixityExponent_ = modeMixityExponent;
    }
} // namespace fundem
