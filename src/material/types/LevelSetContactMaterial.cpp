/// @file LevelSetContactMaterial.cpp
#include "LevelSetContactMaterial.h"

#include "ContactDissipation.h"
#include "math/Constants.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace fundem
{
    bool LevelSetContactMaterial::isValid() const noexcept
    {
        return firstParticleMaterialIndex_ >= 0 && secondParticleMaterialIndex_ >= firstParticleMaterialIndex_ &&
            isFiniteNonnegative(normalStiffnessPerUnitArea_) &&
            isFiniteNonnegative(tangentialStiffnessPerUnitArea_) &&
            isFiniteNonnegative(normalDampingCoefficient_) && isFiniteNonnegative(tangentialDampingCoefficient_) &&
            isFiniteNonnegative(tangentialFrictionCoefficient_) &&
            isFiniteNonnegative(dissipationCoefficient_);
    }

    void LevelSetContactMaterial::setParticleMaterialIndices(
        const ParticleMaterialStorage& particleMaterialStorage,
        int firstParticleMaterialIndex,
        int secondParticleMaterialIndex)
    {
        const auto [lowerIndex, higherIndex] = std::minmax(firstParticleMaterialIndex, secondParticleMaterialIndex);
        if (lowerIndex < 0 || static_cast<std::size_t>(higherIndex) >= particleMaterialStorage.size())
        {
            throw std::out_of_range("Particle material index is outside the host particle material table.");
        }
        firstParticleMaterialIndex_ = lowerIndex;
        secondParticleMaterialIndex_ = higherIndex;
    }

    void LevelSetContactMaterial::setNormalStiffnessPerUnitArea(Real normalStiffnessPerUnitArea) noexcept
    {
        normalStiffnessPerUnitArea_ = normalStiffnessPerUnitArea;
    }

    void LevelSetContactMaterial::setTangentialStiffnessPerUnitArea(Real tangentialStiffnessPerUnitArea) noexcept
    {
        tangentialStiffnessPerUnitArea_ = tangentialStiffnessPerUnitArea;
    }

    void LevelSetContactMaterial::setNormalDampingCoefficient(Real normalDampingCoefficient) noexcept
    {
        normalDampingCoefficient_ = normalDampingCoefficient;
    }

    void LevelSetContactMaterial::setTangentialDampingCoefficient(Real tangentialDampingCoefficient) noexcept
    {
        tangentialDampingCoefficient_ = tangentialDampingCoefficient;
    }

    void LevelSetContactMaterial::setTangentialFrictionCoefficient(Real tangentialFrictionCoefficient) noexcept
    {
        tangentialFrictionCoefficient_ = tangentialFrictionCoefficient;
    }

    void LevelSetContactMaterial::setDissipationCoefficient(Real dissipationCoefficient) noexcept
    {
        dissipationCoefficient_ = dissipationCoefficient;
    }

    void LevelSetContactMaterial::setRestitutionCoefficient(Real restitutionCoefficient) noexcept
    {
        dissipationCoefficient_ = detail::computeDissipationFromRestitution(restitutionCoefficient);
    }

    void LevelSetContactMaterial::setDashpotDampingEnabled(bool enabled) noexcept
    {
        dashpotDampingEnabled_ = enabled;
    }
} // namespace fundem
