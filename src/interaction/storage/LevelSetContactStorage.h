/// @file LevelSetContactStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "interaction/types/LevelSetContact.h"

namespace fundem
{
    /// Nodal contact points for a level-set particle pair batch.
    using LevelSetContactStorage = HostDeviceStorage<LevelSetContact>;
} // namespace fundem
