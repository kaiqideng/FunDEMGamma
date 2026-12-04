/// @file LevelSetParticleNeighborStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "interaction/types/LevelSetParticleNeighbor.h"

namespace fundem
{
    /// Candidate level-set particle pairs and their accumulated contact areas.
    using LevelSetParticleNeighborStorage = HostDeviceStorage<LevelSetParticleNeighbor>;
} // namespace fundem
