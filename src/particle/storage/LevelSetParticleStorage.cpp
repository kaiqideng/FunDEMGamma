/// @file LevelSetParticleStorage.cpp
#include "particle/storage/LevelSetParticleStorage.h"

#include <stdexcept>

namespace fundem
{
    std::size_t LevelSetParticleStorage::add(const LevelSetParticle& particle)
    {
        if (!particle.isValid())
        {
            throw std::invalid_argument("Cannot add an invalid level-set particle.");
        }
        return HostDeviceStorage<LevelSetParticle>::add(particle);
    }
} // namespace fundem
