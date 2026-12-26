/// @file contactMaterialPairs.h
#pragma once

#include "data/HostDeviceStorage.h"

#include "math/Indexing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace fundem::detail
{
    /// Validates both particle material rows and returns the pair in ascending order.
    /// @throws std::out_of_range If either index is outside the particle material table.
    inline std::pair<int, int> checkedParticleMaterialPair(
        std::size_t particleMaterialCount, int firstIndex, int secondIndex)
    {
        const auto [lowerIndex, higherIndex] = std::minmax(firstIndex, secondIndex);
        if (lowerIndex < 0 || static_cast<std::size_t>(higherIndex) >= particleMaterialCount)
        {
            throw std::out_of_range("Particle material index is outside the host particle material table.");
        }
        return {lowerIndex, higherIndex};
    }

    /// Returns the host table length needed for all unordered material pairs including self-pairs.
    inline std::size_t contactMaterialPairCount(std::size_t particleMaterialCount)
    {
        if (particleMaterialCount == 0)
        {
            return 0;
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
        return static_cast<std::size_t>(requiredRows);
    }

    /// Initializes only the new suffix in the same order as unorderedPairIndex().
    /// @tparam t_material Contact law carrying two particle material indices.
    template <class t_material>
    void resizeContactMaterialPairs(HostDeviceStorage<t_material>& materials, std::size_t pairCount)
    {
        const auto previousSize = materials.size();
        int lowerIndex = 0;
        int higherIndex = 0;
        if (pairCount > previousSize && !tryUnorderedPairIndices(lowerIndex, higherIndex, pairCount - 1))
        {
            throw std::length_error("The contact table exceeds the range of particle material indices.");
        }
        materials.resizeHost(pairCount);
        // Walk back from the last pair, assigning indices only to the newly constructed rows.
        for (auto end = pairCount; end > previousSize; --end)
        {
            materials.template host<typename t_material::FirstParticleMaterialIndexField>(end - 1) = lowerIndex;
            materials.template host<typename t_material::SecondParticleMaterialIndexField>(end - 1) = higherIndex;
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

    /// Replaces a pair, taking a copy before growth in case the argument aliases an existing row.
    /// @tparam t_material Contact law indexed by an unordered pair.
    template <class t_material>
    std::size_t storeContactMaterial(HostDeviceStorage<t_material>& materials, const t_material& material)
    {
        const auto pairIndex = unorderedPairIndex(
            material.firstParticleMaterialIndex(), material.secondParticleMaterialIndex());
        if (static_cast<std::uint64_t>(pairIndex) >= std::numeric_limits<std::size_t>::max())
        {
            throw std::length_error("The particle material pair index exceeds the host storage limit.");
        }
        const auto rowIndex = static_cast<std::size_t>(pairIndex);
        if (rowIndex >= materials.size())
        {
            const t_material record = material;
            resizeContactMaterialPairs(materials, rowIndex + 1);
            materials.host(rowIndex) = record;
        }
        else
        {
            materials.host(rowIndex) = material;
        }
        return rowIndex;
    }
} // namespace fundem::detail
