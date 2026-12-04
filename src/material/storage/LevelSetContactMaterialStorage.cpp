/// @file LevelSetContactMaterialStorage.cpp
#include "material/storage/LevelSetContactMaterialStorage.h"

#include "math/Indexing.h"

#include <cstdint>
#include <limits>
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

        const auto pairIndex = unorderedPairIndex(
            material.firstParticleMaterialIndex(), material.secondParticleMaterialIndex());
        if (static_cast<std::uint64_t>(pairIndex) >= std::numeric_limits<std::size_t>::max())
        {
            throw std::length_error("The particle material pair index exceeds the host storage limit.");
        }
        const auto rowIndex = static_cast<std::size_t>(pairIndex);
        // The source may be a row in this table that growth would invalidate.
        const LevelSetContactMaterial record = material;
        if (rowIndex >= size())
        {
            resizeHost(rowIndex + 1);
        }
        host(rowIndex) = record;
        return rowIndex;
    }

    void LevelSetContactMaterialStorage::ensureParticleMaterialCount(std::size_t particleMaterialCount)
    {
        if (particleMaterialCount == 0)
        {
            return;
        }
        if (particleMaterialCount - 1 > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            throw std::length_error("The particle material count exceeds the range of particle material indices.");
        }
        const int lastParticleMaterialIndex = static_cast<int>(particleMaterialCount - 1);
        const auto lastPairIndex = unorderedPairIndex(lastParticleMaterialIndex, lastParticleMaterialIndex);
        const auto requiredRows = static_cast<std::uint64_t>(lastPairIndex) + 1;
        if (requiredRows > std::numeric_limits<std::size_t>::max())
        {
            throw std::length_error("The particle material pair table exceeds the host storage limit.");
        }
        if (requiredRows > size())
        {
            resizeHost(static_cast<std::size_t>(requiredRows));
        }
    }

    void LevelSetContactMaterialStorage::resizeHost(std::size_t pairCount)
    {
        const auto previousSize = size();
        if (pairCount <= previousSize)
        {
            HostDeviceStorage<LevelSetContactMaterial>::resizeHost(pairCount);
            return;
        }

        int lowerIndex = 0;
        int higherIndex = 0;
        if (!tryUnorderedPairIndices(lowerIndex, higherIndex, pairCount - 1))
        {
            throw std::length_error("The contact table exceeds the range of particle material indices.");
        }
        HostDeviceStorage<LevelSetContactMaterial>::resizeHost(pairCount);
        // Walk back from the last pair, assigning indices only to the newly constructed rows.
        for (auto end = pairCount; end > previousSize; --end)
        {
            host<LevelSetContactMaterial::FirstParticleMaterialIndexField>(end - 1) = lowerIndex;
            host<LevelSetContactMaterial::SecondParticleMaterialIndexField>(end - 1) = higherIndex;
            if (lowerIndex == 0)
            {
                --higherIndex;
                lowerIndex = higherIndex;
            }
            else
            {
                --lowerIndex;
            }
        }
    }
} // namespace fundem
