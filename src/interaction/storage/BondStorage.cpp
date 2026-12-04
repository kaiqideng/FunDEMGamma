/// @file BondStorage.cpp
#include "interaction/storage/BondStorage.h"

#include <stdexcept>

namespace fundem
{
    std::size_t BondStorage::add(const Bond& bond)
    {
        if (!bond.isValid())
        {
            throw std::invalid_argument("Cannot add an invalid bond.");
        }
        return HostDeviceStorage<Bond>::add(bond);
    }
} // namespace fundem
