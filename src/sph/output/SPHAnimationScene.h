/// @file SPHAnimationScene.h
#pragma once

#include <filesystem>

namespace fundem
{
    /// Publishes a combined ParaView scene and time series for the saved DEM and SPH frame pairs.
    /// Call after the native DEM animation scene has been saved. Does nothing when there are no frame pairs.
    /// @param animationDirectory Directory containing animation.pvsm, DEM frame files and the fluid subdirectory.
    void writeSPHAnimationScene(const std::filesystem::path& animationDirectory);
} // namespace fundem
