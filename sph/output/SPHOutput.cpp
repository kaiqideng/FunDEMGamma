#include "sph/output/SPHOutput.h"

#include "sph/output/SPHFastStart.h"

#if defined(FUNDEMGAMMA_HAS_HDF5)
#include "data/Hdf5IO.h"
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace fundem
{
    namespace
    {
        constexpr std::string_view k_wallLoadHeader =
            "step,dem_time,level_set_row,load_sample_time,wall_motion_time,"
            "torque_center_x,torque_center_y,torque_center_z,force_x,force_y,force_z,torque_x,torque_y,torque_z";

        /// Reads the final step without scanning earlier CSV rows. Throws on an incomplete or invalid final row.
        /// @param path Existing CSV path.
        /// @param fileSize Existing CSV length [bytes].
        /// @return The final step, or an empty value for an empty or header-only file.
        std::optional<std::size_t> lastWallLoadStep(const std::filesystem::path& path, std::uintmax_t fileSize)
        {
            if (fileSize == 0)
            {
                return std::nullopt;
            }

            // The fixed number of binary64 and integer columns fits in this buffer at full precision.
            std::array<char, 1024> tail;
            const auto readSize = std::min<std::uintmax_t>(fileSize, tail.size());
            std::ifstream stream(path, std::ios::binary);
            stream.seekg(-static_cast<std::streamoff>(readSize), std::ios::end);
            stream.read(tail.data(), static_cast<std::streamsize>(readSize));
            if (!stream || tail[readSize - 1] != '\n')
            {
                throw std::runtime_error("Could not read the final SPH wall-load row: " + path.string());
            }

            const std::string_view contents(tail.data(), readSize - 1);
            const auto lineBreak = contents.rfind('\n');
            const auto lastRow = lineBreak == std::string_view::npos ? contents : contents.substr(lineBreak + 1);
            if (lastRow == k_wallLoadHeader)
            {
                return std::nullopt;
            }

            const auto separator = lastRow.find(',');
            std::size_t stepIndex{};
            if (separator != std::string_view::npos)
            {
                const auto* end = lastRow.data() + separator;
                const auto [position, error] = std::from_chars(lastRow.data(), end, stepIndex);
                if (position == end && error == std::errc{})
                {
                    return stepIndex;
                }
            }
            throw std::runtime_error("Invalid step in the final SPH wall-load row: " + path.string());
        }

        /// Writes a prepared CSV batch and reports errors detected when closing the stream.
        /// @param path File to open.
        /// @param text Complete CSV rows to write.
        /// @param mode File opening mode, selecting replacement or append.
        void writeWallLoadText(const std::filesystem::path& path, std::string_view text, std::ios::openmode mode)
        {
            std::ofstream stream(path, std::ios::binary | mode);
            stream << text;
            stream.close();
            if (!stream)
            {
                throw std::runtime_error("Could not write the SPH wall-load rows: " + path.string());
            }
        }
    } // namespace

    std::string sphAnimationFrameName(std::size_t stepIndex)
    {
        std::ostringstream name;
        name.imbue(std::locale::classic());
        name << "frame_step_" << std::setfill('0') << std::setw(12) << stepIndex << ".vtkhdf";
        return name.str();
    }

    void writeSPHAnimationFrame(
        const std::filesystem::path& path,
        const SPHCouplingResult& result,
        std::size_t stepIndex,
        Real DEMTime)
    {
#if defined(FUNDEMGAMMA_HAS_HDF5)
        if (std::filesystem::exists(path))
        {
            return;
        }
        const std::size_t particleCount = result.fluid_.size();
        constexpr auto k_maximumVtkIndex = static_cast<std::uintmax_t>(std::numeric_limits<std::int64_t>::max());
        if (particleCount > k_maximumVtkIndex || stepIndex > k_maximumVtkIndex)
        {
            throw std::overflow_error("SPH animation point count or step index exceeds VTKHDF integer range.");
        }

        using namespace outputDetail;
        writeFile(path, [&](hid_t file)
        {
            const auto vtk = createGroup(file, "VTKHDF");
            writeVtkType(vtk.id(), "PolyData");
            const auto points = static_cast<std::int64_t>(particleCount);
            writeArray(vtk.id(), "NumberOfPoints", &points, 1);
            writeColumn(vtk.id(), "Points", particleCount, [&](std::size_t row)
            {
                return result.fluid_[row].position_;
            });
            writePolyDataCells({}, vtk.id(), particleCount);

            const auto pointData = createGroup(vtk.id(), "PointData");
            writeColumn(pointData.id(), "original_id", particleCount, [&](std::size_t row)
            {
                return result.fluid_[row].originalId_;
            });
            writeColumn(pointData.id(), "velocity", particleCount, [&](std::size_t row)
            {
                return result.fluid_[row].velocity_;
            });
            writeColumn(pointData.id(), "density", particleCount, [&](std::size_t row)
            {
                return result.fluid_[row].density_;
            });
            writeColumn(pointData.id(), "pressure", particleCount, [&](std::size_t row)
            {
                return result.fluid_[row].pressure_;
            });

            // Keep the same array selection even before the first delayed jet starts.
            if (result.jetCount_ != 0)
            {
                writeColumn(pointData.id(), "jet_index", particleCount, [&](std::size_t row)
                {
                    return result.fluid_[row].jetIndex_;
                });
                writeColumn(pointData.id(), "is_jet_inlet", particleCount, [&](std::size_t row)
                {
                    return result.fluid_[row].isJetInlet_;
                });
            }

            const auto fieldData = createGroup(vtk.id(), "FieldData");
            const auto step = static_cast<std::int64_t>(stepIndex);
            writeArray(fieldData.id(), "dem_step", &step, 1);
            writeArray(fieldData.id(), "dem_time", &DEMTime, 1);
            writeArray(fieldData.id(), "sph_dem_endpoint_time", &result.DEMEndpointTime_, 1);
            writeArray(fieldData.id(), "sph_accepted_time", &result.acceptedTime_, 1);
            writeArray(fieldData.id(), "sph_position_time", &result.positionCommitTime_, 1);
        });
#else
        (void)path;
        (void)result;
        (void)stepIndex;
        (void)DEMTime;
        throw std::logic_error("Writing SPH animation frames requires HDF5 output support.");
#endif
    }

    void writeSPHWallLoads(
        const std::filesystem::path& path,
        const std::vector<WallLoad>& loads,
        const std::vector<SPHFastStartBinding>& wallBindings,
        std::size_t stepIndex,
        Real DEMTime)
    {
        const bool newRun = stepIndex == 0;
        // The initial frame may precede the first exchange and contain only the CSV header.
        if (loads.size() != wallBindings.size() && !(newRun && loads.empty()))
        {
            throw std::invalid_argument("Each SPH wall load must have one corresponding DEM Level Set row.");
        }

        const bool fileExists = !newRun && std::filesystem::exists(path);
        const auto fileSize = fileExists ? std::filesystem::file_size(path) : 0;
        const auto lastStep = lastWallLoadStep(path, fileSize);
        if (lastStep && *lastStep == stepIndex)
        {
            return;
        }
        if (lastStep && *lastStep > stepIndex)
        {
            throw std::invalid_argument("SPH wall-load steps must be written in ascending order.");
        }

        std::ostringstream rows;
        rows.imbue(std::locale::classic());
        rows << std::setprecision(std::numeric_limits<Real>::max_digits10);
        if (fileSize == 0)
        {
            rows << k_wallLoadHeader << '\n';
        }
        for (std::size_t owner = 0; owner < loads.size(); ++owner)
        {
            const auto& load = loads[owner];
            const auto& torqueCenter = load.torqueCenter_;
            const auto& force = load.force_;
            const auto& torque = load.torque_;
            rows << stepIndex << ',' << DEMTime << ',' << wallBindings[owner].levelSetRow_ << ','
                 << load.sampleTime_ << ',' << load.wallMotionTime_ << ','
                 << torqueCenter.x << ',' << torqueCenter.y << ',' << torqueCenter.z << ','
                 << force.x << ',' << force.y << ',' << force.z << ','
                 << torque.x << ',' << torque.y << ',' << torque.z << '\n';
        }
        const std::string text = rows.str();
        if (text.empty())
        {
            return;
        }

        if (!fileExists && !path.parent_path().empty())
        {
            std::filesystem::create_directories(path.parent_path());
        }
        if (newRun)
        {
            auto temporaryPath = path;
            temporaryPath += ".tmp";
            try
            {
                writeWallLoadText(temporaryPath, text, std::ios::trunc);
                std::filesystem::rename(temporaryPath, path);
            }
            catch (...)
            {
                std::error_code removeError;
                std::filesystem::remove(temporaryPath, removeError);
                throw;
            }
            return;
        }

        try
        {
            writeWallLoadText(path, text, std::ios::app);
        }
        catch (...)
        {
            // An I/O failure may leave only part of a step on disk. Restore it for a retry.
            std::error_code rollbackError;
            if (fileExists)
            {
                std::filesystem::resize_file(path, fileSize, rollbackError);
            }
            else
            {
                std::filesystem::remove(path, rollbackError);
            }
            if (rollbackError)
            {
                std::throw_with_nested(
                    std::filesystem::filesystem_error("Could not restore the SPH wall-load CSV", path, rollbackError));
            }
            throw;
        }
    }
} // namespace fundem
