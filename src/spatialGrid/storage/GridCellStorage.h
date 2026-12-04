/// @file GridCellStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "spatialGrid/types/GridCell.h"

namespace fundem
{
    /// Grid cell ranges stored as host rows and one device column per field.
    using GridCellStorage = HostDeviceStorage<GridCell>;
} // namespace fundem
