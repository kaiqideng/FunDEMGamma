/// @file SPHParticleStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "particle/types/SPHParticle.h"

#include <cstddef>

namespace fundem
{
    /// Owns SPH host particle rows and, in CUDA builds, the associated device columns.
    class SPHParticleStorage : public HostDeviceStorage<SPHParticle>
    {
    public:
        using HostDeviceStorage<SPHParticle>::HostDeviceStorage;

        /// Appends a valid SPH particle to the host table.
        /// @param particle Fluid particle to append.
        /// @return Index of the new host row.
        /// @throws std::invalid_argument if the particle fails isValid(). Storage state is preserved on rejection.
        std::size_t add(const SPHParticle& particle);
    };
} // namespace fundem
