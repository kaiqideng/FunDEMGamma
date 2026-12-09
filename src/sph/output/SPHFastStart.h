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
        std::size_t levelSetRow{};
        int geometryIndex{};
        bool moving{};
    };

    /// Coupling data stored alongside the native DEM model and state.
    struct SPHFastStartData
    {
        SPHBackendFastStartData backend;
        std::vector<SPHFastStartBinding> wallBindings;
        std::vector<WallMotion> previousWallMotions;
        Real previousDEMTime{};
        std::optional<Real> wallSpacing;
        Vec3 wallLatticeOrigin{};
        bool wallLoadOutputEnabled{};
        int cpuThreadCount{};
    };

    /// Reads the coupled extension from an already open checkpoint.
    void readSPHFastStart(SPHFastStartData& data, const FastStartFile& file);

    /// Writes the coupled extension into an already open checkpoint.
    void writeSPHFastStart(const FastStartFile& file, const SPHFastStartData& data);
}