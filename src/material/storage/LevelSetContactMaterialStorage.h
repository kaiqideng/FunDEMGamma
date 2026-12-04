/// @file LevelSetContactMaterialStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "material/types/LevelSetContactMaterial.h"

#include <cstddef>

namespace fundem
{
    /// Stores level-set contact properties by unordered particle material pair.
    class LevelSetContactMaterialStorage : public HostDeviceStorage<LevelSetContactMaterial>
    {
    public:
        /// Creates a host table with the requested prefix of default material pairs.
        /// @param pairCount Number of rows in the unordered-pair layout.
        explicit LevelSetContactMaterialStorage(std::size_t pairCount = 0);

        /// Writes the complete host record at its pair index and returns that index.
        /// @throws std::invalid_argument if material.isValid() is false.
        std::size_t add(const LevelSetContactMaterial& material);

        /// Grows the host table to cover all pairs of particleMaterialCount particle materials, including self-pairs.
        void ensureParticleMaterialCount(std::size_t particleMaterialCount);

    private:
        /// Preserves the common prefix and initializes new host rows as valid default pairs.
        void resizeHost(std::size_t pairCount);
    };
} // namespace fundem
