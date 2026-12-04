/// @file NeighborRangeStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "interaction/types/NeighborRange.h"

namespace fundem
{
    /// Current candidate or contact ranges indexed by their search owner.
    using NeighborRangeStorage = NeighborRange::Storage;
} // namespace fundem
