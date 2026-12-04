/// @file SphereRelatedContactHistoryStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "interaction/types/SphereRelatedContactHistory.h"

namespace fundem
{
    /// Spring histories for one sphere-sphere or sphere-level-set contact batch.
    using SphereRelatedContactHistoryStorage = HostDeviceStorage<SphereRelatedContactHistory>;
} // namespace fundem
