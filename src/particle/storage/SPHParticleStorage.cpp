/// @file SPHParticleStorage.cpp
#include "particle/storage/SPHParticleStorage.h"

#include <stdexcept>

namespace fundem
{
    std::size_t SPHParticleStorage::add(const SPHParticle& particle)
    {
        if (!particle.isValid())
        {
            throw std::invalid_argument("Supply valid SPH particle properties and initial state.");
        }
        return HostDeviceStorage<SPHParticle>::add(particle);
    }
} // namespace fundem
