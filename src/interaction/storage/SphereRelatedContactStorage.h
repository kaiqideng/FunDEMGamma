/// @file SphereRelatedContactStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "interaction/types/SphereRelatedContact.h"

namespace fundem
{
    /// Contact points for one sphere-sphere or sphere-level-set batch.
    using SphereRelatedContactStorage = HostDeviceStorage<SphereRelatedContact>;
} // namespace fundem
