/// @file SPHFastStart.h
#pragma once

#include "sph/SPHFastStartData.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace fundem
{
    class FastStartFile;

    /// Associates one wall owner in native sample order with its DEM particle row.
    struct SPHFastStartBinding
    {
        std::size_t levelSetRow_{};
        int geometryIndex_{};
        bool moving_{};
    };

    /// Coupling data stored alongside the native DEM model and state.
    struct SPHFastStartData
    {
        SPHBackendFastStartData backend_;
        std::vector<SPHFastStartBinding> wallBindings_;
        std::vector<WallMotion> previousWallMotions_;
        Real previousDEMTime_{};
        std::optional<Real> wallSpacing_;
        Vec3 wallLatticeOrigin_{};
        bool wallLoadOutputEnabled_{};
        int cpuThreadCount_{};
    };

    /// Reads the coupled extension from an already open checkpoint.
    void readSPHFastStart(SPHFastStartData& data, const FastStartFile& file);

    /// Writes the coupled extension into an already open checkpoint.
    void writeSPHFastStart(const FastStartFile& file, const SPHFastStartData& data);
}