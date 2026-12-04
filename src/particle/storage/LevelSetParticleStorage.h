/// @file LevelSetParticleStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "particle/types/LevelSetParticle.h"

#include <cstddef>

namespace fundem
{
    /// Level-set particle table with host rows and one device column per particle field.
    class LevelSetParticleStorage : public HostDeviceStorage<LevelSetParticle>
    {
    public:
        using HostDeviceStorage<LevelSetParticle>::HostDeviceStorage;

        /// Appends a valid level-set particle to the host table and returns its row index.
        /// @throws std::invalid_argument if the particle fails isValid().
        std::size_t add(const LevelSetParticle& particle);
    };
} // namespace fundem
