/// @file LevelSetContactMaterialStorage.cpp
#include "material/storage/LevelSetContactMaterialStorage.h"

#include "contactMaterialPairs.h"

#include <stdexcept>

namespace fundem
{
    LevelSetContactMaterialStorage::LevelSetContactMaterialStorage(std::size_t pairCount)
    {
        resizeHost(pairCount);
    }

    std::size_t LevelSetContactMaterialStorage::add(const LevelSetContactMaterial& material)
    {
        if (!material.isValid())
        {
            throw std::invalid_argument("Cannot add an invalid level-set contact material.");
        }
        return detail::storeContactMaterial(*this, material);
    }

    void LevelSetContactMaterialStorage::ensureParticleMaterialCount(std::size_t particleMaterialCount)
    {
        const auto requiredRows = detail::contactMaterialPairCount(particleMaterialCount);
        if (requiredRows > size())
        {
            resizeHost(requiredRows);
        }
    }

    void LevelSetContactMaterialStorage::resizeHost(std::size_t pairCount)
    {
        detail::resizeContactMaterialPairs(*this, pairCount);
    }
} // namespace fundem
