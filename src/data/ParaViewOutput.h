/// @file ParaViewOutput.h
#pragma once

#include "math/Vec3.h"
#include "particle/storage/LevelSetParticleStorage.h"

#include <filesystem>

namespace fundem
{
    /// Writes a ParaView 6.1 scene with independent particle and ground displays.
    void writeAnimationScene(const std::filesystem::path& animationDirectory, const Vec3& minimumBoundary,
                             const Vec3& maximumBoundary, const LevelSetParticleStorage& levelSetParticles);
} // namespace fundem
