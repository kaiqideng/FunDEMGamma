/// @file SphereStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "particle/types/Sphere.h"

#include <cstddef>

namespace fundem
{
    /// Sphere table with host rows and one device column per particle field.
    class SphereStorage : public HostDeviceStorage<Sphere>
    {
    public:
        using HostDeviceStorage<Sphere>::HostDeviceStorage;

        /// Appends a valid sphere to the host table and returns its row index.
        /// @throws std::invalid_argument if the particle fails isValid().
        std::size_t add(const Sphere& sphere);
    };
} // namespace fundem
