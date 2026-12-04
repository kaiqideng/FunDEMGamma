/// @file GlobalSurfaceNodeStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "interaction/types/GlobalSurfaceNode.h"

namespace fundem
{
    /// Expanded surface-node table indexed by level-set contacts.
    using GlobalSurfaceNodeStorage = HostDeviceStorage<GlobalSurfaceNode>;
} // namespace fundem
