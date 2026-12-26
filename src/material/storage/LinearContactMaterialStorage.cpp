/// @file LinearContactMaterialStorage.cpp
#include "material/storage/LinearContactMaterialStorage.h"

#include "contactMaterialPairs.h"

#include <stdexcept>

namespace fundem
{
    LinearContactMaterialStorage::LinearContactMaterialStorage(std::size_t pairCount)
    {
        resizeHost(pairCount);
    }

    std::size_t LinearContactMaterialStorage::add(const LinearContactMaterial& material)
    {
        if (!material.isValid())
        {
            throw std::invalid_argument("Cannot add an invalid linear contact material.");
        }
        return detail::storeContactMaterial(*this, material);
    }

    void LinearContactMaterialStorage::ensureParticleMaterialCount(std::size_t particleMaterialCount)
    {
        const auto requiredRows = detail::contactMaterialPairCount(particleMaterialCount);
        if (requiredRows > size())
        {
            resizeHost(requiredRows);
        }
    }

    void LinearContactMaterialStorage::resizeHost(std::size_t pairCount)
    {
        detail::resizeContactMaterialPairs(*this, pairCount);
    }
} // namespace fundem
