/// @file ParticleMaterialStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "material/types/ParticleMaterial.h"

#include <cstddef>

namespace fundem
{
    /// Particle material table indexed by particles, with one device array per particle material property.
    class ParticleMaterialStorage : public HostDeviceStorage<ParticleMaterial>
    {
    public:
        using HostDeviceStorage<ParticleMaterial>::HostDeviceStorage;

        /// Appends a valid host particle material and returns its row index.
        /// @throws std::invalid_argument if the particle material fails isValid().
        std::size_t add(const ParticleMaterial& particleMaterial);
    };
} // namespace fundem
