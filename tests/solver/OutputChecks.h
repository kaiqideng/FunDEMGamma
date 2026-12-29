#pragma once

#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace fundem::test
{
    inline std::string readOutputText(const std::filesystem::path& path)
    {
        std::ifstream stream(path);
        if (!stream)
        {
            throw std::runtime_error("Missing solver output " + path.string());
        }
        return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    }

    /// A native run must expose one ParaView entry point, including in a coupled run.
    inline std::string readAnimationScene(const std::filesystem::path& visualization)
    {
        const auto scene = visualization / "scene.pvsm";
        const auto output = visualization.parent_path();
        for (const auto& entry : std::filesystem::recursive_directory_iterator(output))
        {
            if (entry.path().extension() == ".pvsm" && entry.path() != scene)
            {
                throw std::runtime_error("Unexpected second ParaView scene " + entry.path().string());
            }
        }
        for (const auto* legacy : {"animation", "diagnostics", "restart.fstart"})
        {
            if (std::filesystem::exists(output / legacy))
            {
                throw std::runtime_error("Unexpected legacy solver output " + (output / legacy).string());
            }
        }
        return readOutputText(scene);
    }
} // namespace fundem::test
