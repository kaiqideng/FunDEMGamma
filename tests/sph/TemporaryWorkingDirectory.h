#pragma once

#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace fundem::test
{
    /// Gives each test process its own working directory for native SPHinXsys output.
    class TemporaryWorkingDirectory
    {
    public:
        TemporaryWorkingDirectory() : previous_(std::filesystem::current_path())
        {
            const auto temporaryRoot = std::filesystem::temp_directory_path();
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            for (int attempt = 0; attempt < 100; ++attempt)
            {
                auto path = temporaryRoot /
                            ("fundem-sph-test-" + std::to_string(stamp) + "-" + std::to_string(attempt));
                if (std::filesystem::create_directory(path))
                {
                    std::error_code changeError;
                    std::filesystem::current_path(path, changeError);
                    if (changeError)
                    {
                        std::error_code ignored;
                        std::filesystem::remove(path, ignored);
                        throw std::filesystem::filesystem_error("Cannot enter temporary SPH test directory",
                                                                path, changeError);
                    }
                    path_ = std::move(path);
                    return;
                }
            }
            throw std::runtime_error("Cannot create a unique temporary SPH test directory.");
        }

        ~TemporaryWorkingDirectory()
        {
            std::error_code error;
            std::filesystem::current_path(previous_, error);
            if (!error)
            {
                std::filesystem::remove_all(path_, error);
            }
        }

        TemporaryWorkingDirectory(const TemporaryWorkingDirectory&) = delete;
        TemporaryWorkingDirectory& operator=(const TemporaryWorkingDirectory&) = delete;

    private:
        std::filesystem::path previous_;
        std::filesystem::path path_;
    };
} // namespace fundem::test
