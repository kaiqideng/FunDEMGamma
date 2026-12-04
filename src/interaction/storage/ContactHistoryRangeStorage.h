/// @file ContactHistoryRangeStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "interaction/types/ContactHistoryRange.h"

namespace fundem
{
    /// Previous contact-history range ends indexed by their search owner.
    using ContactHistoryRangeStorage = HostDeviceStorage<ContactHistoryRange>;
} // namespace fundem
