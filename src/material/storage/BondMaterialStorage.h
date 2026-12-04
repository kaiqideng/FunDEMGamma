/// @file BondMaterialStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "material/types/BondMaterial.h"

#include <cstddef>

namespace fundem
{
    /// Bond material table with one device column per material property.
    class BondMaterialStorage : public HostDeviceStorage<BondMaterial>
    {
    public:
        using HostDeviceStorage<BondMaterial>::HostDeviceStorage;

        /// Appends a valid host material and returns its row index.
        /// @throws std::invalid_argument if the material fails isValid().
        std::size_t add(const BondMaterial& material);
    };
} // namespace fundem
