/// @file SPHOutput.h
#pragma once

#include "data/AnimationLayout.h"
#include "math/Constants.h"
#include "sph/SPHTypes.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace fundem
{
    struct SPHFastStartBinding;

    /// Names a fluid animation frame using the same step numbering as the DEM animation.
    /// @param stepIndex Completed DEM step, or zero for the initial frame.
    /// @param layout Native solver or desktop project naming convention.
    /// @return Frame filename, without a directory.
    std::string sphAnimationFrameName(std::size_t stepIndex, AnimationLayout layout = AnimationLayout::Solver);

    /// Publishes one VTKHDF point cloud with its DEM and native SPH times. An existing frame is retained.
    /// @param path Destination path, including the filename.
    /// @param result Latest accepted SPH snapshot, in original particle order.
    /// @param stepIndex Completed DEM step, or zero for the initial frame.
    /// @param DEMTime DEM observation time [s].
    void writeSPHAnimationFrame(
        const std::filesystem::path& path,
        const SPHCouplingResult& result,
        std::size_t stepIndex,
        Real DEMTime);

    /// Starts a single-writer CSV at step zero and appends owner-ordered reactions at subsequent steps.
    /// A retry at the last positive step leaves the file unchanged. Steps must be in ascending order.
    /// @param path Destination path, including the filename.
    /// @param loads Latest accepted reactions, expressed in world coordinates.
    /// @param wallBindings Native DEM rows in owner order. The initial frame may have no loads yet.
    /// @param stepIndex Completed DEM step, or zero for the initial reactions.
    /// @param DEMTime DEM observation time [s].
    void writeSPHWallLoads(
        const std::filesystem::path& path,
        const std::vector<WallLoad>& loads,
        const std::vector<SPHFastStartBinding>& wallBindings,
        std::size_t stepIndex,
        Real DEMTime);
} // namespace fundem
