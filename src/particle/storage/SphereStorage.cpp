/// @file SphereStorage.cpp
#include "particle/storage/SphereStorage.h"

#include <stdexcept>

namespace fundem
{
    std::size_t SphereStorage::add(const Sphere& sphere)
    {
        if (!sphere.isValid())
        {
            throw std::invalid_argument("Cannot add an invalid sphere.");
        }
        return HostDeviceStorage<Sphere>::add(sphere);
    }
} // namespace fundem
