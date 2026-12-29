/// @file AnimationLayout.h
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>

namespace fundem
{
    /// Selects native solver output or the existing desktop project recording layout.
    enum class AnimationLayout
    {
        Solver,
        Project
    };

    /// Returns the filename prefix preceding the completed DEM step in either population.
    inline constexpr std::string_view animationFramePrefix(AnimationLayout layout) noexcept
    {
        return layout == AnimationLayout::Project ? "frame_step_" : "step_";
    }

    /// Formats the integration step with at least twelve digits, independent of the process locale.
    inline std::string animationFrameName(std::size_t stepIndex, AnimationLayout layout = AnimationLayout::Solver)
    {
        const auto digits = std::to_string(stepIndex);
        std::string name(animationFramePrefix(layout));
        if (digits.size() < 12)
        {
            name.append(12 - digits.size(), '0');
        }
        return name + digits + ".vtkhdf";
    }

    /// Accepts only regular step names, excluding geometry, temporary files and series indexes.
    inline bool isAnimationFrameName(std::string_view name, AnimationLayout layout) noexcept
    {
        const auto prefix = animationFramePrefix(layout);
        constexpr std::string_view k_suffix{".vtkhdf"};
        return name.size() >= prefix.size() + 12 + k_suffix.size() &&
               name.substr(0, prefix.size()) == prefix &&
               name.substr(name.size() - k_suffix.size()) == k_suffix &&
               std::all_of(name.begin() + prefix.size(), name.end() - k_suffix.size(), [](char digit)
               {
                   return digit >= '0' && digit <= '9';
               });
    }
} // namespace fundem
