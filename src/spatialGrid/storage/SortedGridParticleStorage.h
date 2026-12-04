/// @file SortedGridParticleStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "spatialGrid/types/SortedGridParticle.h"

namespace fundem
{
    /// Grid-sorted particle entries stored as host rows and one device column per field.
    using SortedGridParticleStorage = HostDeviceStorage<SortedGridParticle>;
} // namespace fundem
