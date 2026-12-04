/// @file ParticleMaterialStorage.cpp
#include "ParticleMaterialStorage.h"

#include <stdexcept>

namespace fundem
{
    std::size_t ParticleMaterialStorage::add(const ParticleMaterial& particleMaterial)
    {
        if (!particleMaterial.isValid())
        {
            throw std::invalid_argument("Cannot add an invalid particle material.");
        }
        return HostDeviceStorage<ParticleMaterial>::add(particleMaterial);
    }
} // namespace fundem
