/// @file ParaViewOutput.h
#pragma once

#include "data/AnimationLayout.h"
#include "math/Vec3.h"
#include "particle/storage/LevelSetParticleStorage.h"

#include <filesystem>

namespace fundem
{
    /// Writes a ParaView 6.1 scene with independent particle and ground displays.
    /// The solver uses visualization/dem for frames. Project recordings keep them beside the scene.
    void writeAnimationScene(const std::filesystem::path& animationDirectory, const Vec3& minimumBoundary,
                             const Vec3& maximumBoundary, const LevelSetParticleStorage& levelSetParticles,
                             AnimationLayout layout = AnimationLayout::Solver);
} // namespace fundem
