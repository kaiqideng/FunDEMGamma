/// @file BondMaterialStorage.cpp
#include "BondMaterialStorage.h"

#include <stdexcept>

namespace fundem
{
    std::size_t BondMaterialStorage::add(const BondMaterial& material)
    {
        if (!material.isValid())
        {
            throw std::invalid_argument("Cannot add an invalid bond material.");
        }
        return HostDeviceStorage<BondMaterial>::add(material);
    }
} // namespace fundem
