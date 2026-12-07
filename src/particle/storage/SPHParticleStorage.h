/// @file SPHParticleStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "particle/types/SPHParticle.h"

namespace fundem
{
    /// Host particle rows and, in CUDA builds, the associated device columns.
    using SPHParticleStorage = HostDeviceStorage<SPHParticle>;
} // namespace fundem
