/// @file LevelSetContactHistoryStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "interaction/types/LevelSetContactHistory.h"

namespace fundem
{
    /// Tangential spring histories grouped by global surface node.
    using LevelSetContactHistoryStorage = HostDeviceStorage<LevelSetContactHistory>;
} // namespace fundem
