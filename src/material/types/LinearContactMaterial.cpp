/// @file LinearContactMaterial.cpp
#include "LinearContactMaterial.h"

#include "ContactDissipation.h"
#include "material/storage/contactMaterialPairs.h"
#include "math/Constants.h"

#include <tuple>

namespace fundem
{
    bool LinearContactMaterial::isValid() const noexcept
    {
        return firstParticleMaterialIndex_ >= 0 && secondParticleMaterialIndex_ >= firstParticleMaterialIndex_ &&
            isFiniteNonnegative(normalStiffness_) && isFiniteNonnegative(slidingStiffness_) &&
            isFiniteNonnegative(rollingStiffness_) && isFiniteNonnegative(torsionalStiffness_) &&
            isFiniteNonnegative(normalDampingCoefficient_) && isFiniteNonnegative(slidingDampingCoefficient_) &&
            isFiniteNonnegative(rollingDampingCoefficient_) && isFiniteNonnegative(torsionalDampingCoefficient_) &&
            isFiniteNonnegative(slidingFrictionCoefficient_) && isFiniteNonnegative(rollingFrictionCoefficient_) &&
            isFiniteNonnegative(torsionalFrictionCoefficient_) &&
            isFiniteNonnegative(dissipationCoefficient_);
    }

    void LinearContactMaterial::setParticleMaterialIndices(
        const ParticleMaterialStorage& particleMaterialStorage,
        int firstParticleMaterialIndex,
        int secondParticleMaterialIndex)
    {
        std::tie(firstParticleMaterialIndex_, secondParticleMaterialIndex_) = detail::checkedParticleMaterialPair(
            particleMaterialStorage.size(), firstParticleMaterialIndex, secondParticleMaterialIndex);
    }

    void LinearContactMaterial::setNormalStiffness(Real normalStiffness) noexcept
    {
        normalStiffness_ = normalStiffness;
    }

    void LinearContactMaterial::setSlidingStiffness(Real slidingStiffness) noexcept
    {
        slidingStiffness_ = slidingStiffness;
    }

    void LinearContactMaterial::setRollingStiffness(Real rollingStiffness) noexcept
    {
        rollingStiffness_ = rollingStiffness;
    }

    void LinearContactMaterial::setTorsionalStiffness(Real torsionalStiffness) noexcept
    {
        torsionalStiffness_ = torsionalStiffness;
    }

    void LinearContactMaterial::setNormalDampingCoefficient(Real normalDampingCoefficient) noexcept
    {
        normalDampingCoefficient_ = normalDampingCoefficient;
    }

    void LinearContactMaterial::setSlidingDampingCoefficient(Real slidingDampingCoefficient) noexcept
    {
        slidingDampingCoefficient_ = slidingDampingCoefficient;
    }

    void LinearContactMaterial::setRollingDampingCoefficient(Real rollingDampingCoefficient) noexcept
    {
        rollingDampingCoefficient_ = rollingDampingCoefficient;
    }

    void LinearContactMaterial::setTorsionalDampingCoefficient(Real torsionalDampingCoefficient) noexcept
    {
        torsionalDampingCoefficient_ = torsionalDampingCoefficient;
    }

    void LinearContactMaterial::setSlidingFrictionCoefficient(Real slidingFrictionCoefficient) noexcept
    {
        slidingFrictionCoefficient_ = slidingFrictionCoefficient;
    }

    void LinearContactMaterial::setRollingFrictionCoefficient(Real rollingFrictionCoefficient) noexcept
    {
        rollingFrictionCoefficient_ = rollingFrictionCoefficient;
    }

    void LinearContactMaterial::setTorsionalFrictionCoefficient(Real torsionalFrictionCoefficient) noexcept
    {
        torsionalFrictionCoefficient_ = torsionalFrictionCoefficient;
    }

    void LinearContactMaterial::setDissipationCoefficient(Real dissipationCoefficient) noexcept
    {
        dissipationCoefficient_ = dissipationCoefficient;
    }

    void LinearContactMaterial::setRestitutionCoefficient(Real restitutionCoefficient) noexcept
    {
        dissipationCoefficient_ = detail::computeDissipationFromRestitution(restitutionCoefficient);
    }

    void LinearContactMaterial::setStiffnessEnabled(bool enabled) noexcept
    {
        stiffnessEnabled_ = enabled;
    }

    void LinearContactMaterial::setDashpotDampingEnabled(bool enabled) noexcept
    {
        dashpotDampingEnabled_ = enabled;
    }
} // namespace fundem
