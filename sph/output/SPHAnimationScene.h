/// @file SPHAnimationScene.h
#pragma once

#include "data/AnimationLayout.h"

#include <cstddef>
#include <filesystem>
#include <utility>
#include <vector>

namespace fundem
{
    /// Publishes a combined ParaView scene and time series for the saved DEM and SPH frame pairs.
    /// Call after the native DEM animation scene has been saved. Does nothing when there are no frame pairs.
    /// @param visualizationDirectory Root of the solver's DEM and SPH output directories.
    void writeSPHAnimationScene(const std::filesystem::path& visualizationDirectory);

    /// Publishes desktop series from the committed project timeline without opening any VTKHDF files.
    /// @param animationDirectory Project animation folder containing animation.pvsm and the fluid subfolder.
    /// @param frameTimes Cumulative step and recorded time in seconds for each published frame, in order.
    void writeSPHProjectAnimationScene(
        const std::filesystem::path& animationDirectory,
        const std::vector<std::pair<std::size_t, double>>& frameTimes);
} // namespace fundem
