/// @file BondStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "interaction/types/Bond.h"

#include <cstddef>

namespace fundem
{
    /// Particle bonds stored as host rows and field arrays on the owning GPU.
    class BondStorage : public HostDeviceStorage<Bond>
    {
    public:
        using HostDeviceStorage<Bond>::HostDeviceStorage;

        /// Appends a valid bond to the host table and returns its row index.
        /// @throws std::invalid_argument if the bond fails isValid().
        std::size_t add(const Bond& bond);
    };
} // namespace fundem
