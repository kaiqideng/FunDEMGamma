/// @file SPHAnimationScene.cpp
#include "SPHAnimationScene.h"

#include "data/Hdf5IO.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace fundem
{
    namespace
    {
        /// One matching DEM and SPH filename and the recorded simulation time.
        struct FramePair
        {
            std::string name_; ///< Filename shared by both frame files.
            double time_{}; ///< Saved DEM time [s].
        };

        /// Reads the DEM frame time used for both series.
        /// @param path Path of a paired DEM animation frame.
        /// @return Exact saved scene time [s].
        double readAnimationFrameTime(const std::filesystem::path& path)
        {
            using namespace outputDetail;
            const File file{H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
            const Attribute time{H5Aopen_by_name(file.id(), "/ONDEM/Scene", "time", H5P_DEFAULT, H5P_DEFAULT)};
            const DataSpace space{H5Aget_space(time.id())};
            double value{};
            if (H5Sget_simple_extent_type(space.id()) != H5S_SCALAR ||
                H5Aread(time.id(), H5T_NATIVE_DOUBLE, &value) < 0 || !std::isfinite(value))
            {
                throw std::runtime_error("Invalid DEM animation time in " + path.string());
            }
            return value;
        }

        /// Finds all complete frame pairs and reads their DEM times in global step order.
        /// @return Frames in strictly increasing time order, or an empty vector if none are paired.
        std::vector<FramePair> collectFramePairs(
            const std::filesystem::path& demDirectory,
            const std::filesystem::path& fluidDirectory)
        {
            std::vector<FramePair> pairs;
            if (!std::filesystem::is_directory(demDirectory) || !std::filesystem::is_directory(fluidDirectory))
            {
                return pairs;
            }

            for (const auto& entry : std::filesystem::directory_iterator(demDirectory))
            {
                auto name = entry.path().filename().string();
                if (isAnimationFrameName(name, AnimationLayout::Solver) && entry.is_regular_file() &&
                    std::filesystem::is_regular_file(fluidDirectory / name))
                {
                    pairs.push_back({std::move(name), readAnimationFrameTime(entry.path())});
                }
            }
            std::sort(pairs.begin(),
                      pairs.end(),
                      [](const FramePair& first, const FramePair& second)
                      {
                          return first.name_.size() == second.name_.size() ? first.name_ < second.name_
                                                                         : first.name_.size() < second.name_.size();
                      });
            for (std::size_t index = 1; index < pairs.size(); ++index)
            {
                if (!(pairs[index].time_ > pairs[index - 1].time_))
                {
                    throw std::runtime_error("DEM animation frame times must increase in global step order.");
                }
            }
            return pairs;
        }

        /// Formats a ParaView JSON file series with paths relative to the series file.
        /// @param pairs Saved frame pairs in playback order.
        /// @param prefix Relative path prefix for this population.
        /// @return File series document.
        std::string formatSeries(const std::vector<FramePair>& pairs, std::string_view prefix)
        {
            std::ostringstream series;
            series.imbue(std::locale::classic());
            series << std::setprecision(std::numeric_limits<double>::max_digits10);
            series << "{\n  \"file-series-version\": \"1.0\",\n  \"files\": [\n";
            for (std::size_t index = 0; index < pairs.size(); ++index)
            {
                const auto& pair = pairs[index];
                // The validated frame names contain fixed ASCII text and decimal digits only.
                series << "    { \"name\": \"" << prefix << pair.name_ << "\", \"time\": " << pair.time_ << " }"
                       << (index + 1 == pairs.size() ? "\n" : ",\n");
            }
            series << "  ]\n}\n";
            return series.str();
        }

        /// Locates an anchor in the native Gamma-generated ParaView state.
        /// @param scene Native or partially augmented state text.
        /// @param anchor Exact markup emitted by the Gamma scene writer.
        /// @param from Offset at which to start searching.
        /// @return Offset of the anchor. Throws when the state layout has changed.
        std::size_t requireSceneAnchor(std::string_view scene, std::string_view anchor, std::size_t from = 0)
        {
            const auto position = scene.find(anchor, from);
            if (position == std::string_view::npos)
            {
                throw std::runtime_error("The native animation scene is missing " + std::string(anchor));
            }
            return position;
        }

        /// Replaces a complete property in the native Gamma-generated ParaView state.
        /// @param[in,out] scene State text to update.
        /// @param property Opening attribute prefix for the property.
        /// @param replacement Complete property markup including the closing tag.
        void replaceSceneProperty(std::string& scene, std::string_view property, std::string_view replacement)
        {
            constexpr std::string_view closingTag{"</Property>"};
            const auto begin = requireSceneAnchor(scene, property);
            const auto end = requireSceneAnchor(scene, closingTag, begin) + closingTag.size();
            scene.replace(begin, end - begin, replacement);
        }

        /// Adds paired readers to the native state while preserving its geometry filters and camera.
        /// @param path Native DEM animation state path.
        /// @return Combined ParaView state text.
        std::string makeCouplingScene(const std::filesystem::path& path, AnimationLayout layout)
        {
            std::ifstream source(path, std::ios::binary);
            source.exceptions(std::ios::badbit | std::ios::failbit);
            std::string scene(std::istreambuf_iterator<char>{source}, std::istreambuf_iterator<char>{});

            // Re-indexing a completed run must not add the fluid source twice.
            if (scene.find(R"xml(<Item id="12" name="SPH fluid"/>)xml") != std::string::npos)
            {
                return scene;
            }

            constexpr std::string_view firstFileElement{"<Element index=\"0\" value=\""};
            const auto fileProperty = requireSceneAnchor(scene, "<Property name=\"FileName\"");
            const auto fileBegin = requireSceneAnchor(scene, firstFileElement, fileProperty) + firstFileElement.size();
            const auto fileEnd = requireSceneAnchor(scene, "\"", fileBegin);
            const auto fileName = scene.rfind('/', fileEnd);
            if (fileName == std::string::npos || fileName < fileBegin)
            {
                throw std::runtime_error("The native animation scene does not specify a frame directory.");
            }
            // The native writer has already escaped the path and mapped mounted Windows drives under WSL.
            const auto demDirectory = scene.substr(fileBegin, fileName + 1 - fileBegin);
            const auto fluidSeries = layout == AnimationLayout::Project
                                         ? demDirectory + "fluid.vtkhdf.series"
                                         : demDirectory.substr(0, demDirectory.rfind("dem/")) + "sph/sph.vtkhdf.series";
            const auto seriesFileProperty = [](const std::string& seriesPath)
            {
                return std::string{"<Property name=\"FileName\" number_of_elements=\"1\">\n"} +
                       "      <Element index=\"0\" value=\"" + seriesPath + "\"/>\n    </Property>";
            };
            replaceSceneProperty(scene, "<Property name=\"FileName\"",
                                 seriesFileProperty(demDirectory + "dem.vtkhdf.series"));

            // The native state reserves IDs 1 through 11, including the optional ground display.
            const auto view = requireSceneAnchor(scene, "  <Proxy group=\"views\" type=\"RenderView\"");
            scene.insert(view,
                         std::string{R"xml(  <Proxy group="sources" type="HDFReader" id="12" servers="1">
    )xml"} + seriesFileProperty(fluidSeries) +
                             R"xml(
  </Proxy>
  <Proxy group="representations" type="GeometryRepresentation" id="13" servers="21">
    <Property name="Input" number_of_elements="1"><Proxy value="12" output_port="0"/></Property>
    <Property name="Visibility" number_of_elements="1"><Element index="0" value="1"/></Property>
    <Property name="Representation" number_of_elements="1"><Element index="0" value="Points"/></Property>
    <Property name="PointSize" number_of_elements="1"><Element index="0" value="4"/></Property>
    <Property name="DiffuseColor" number_of_elements="3">
      <Element index="0" value="0.18"/><Element index="1" value="0.58"/><Element index="2" value="0.92"/>
    </Property>
  </Proxy>
)xml");
            const bool hasGround = scene.find("<Proxy value=\"11\"/>") != std::string::npos;
            const std::string viewRepresentations =
                std::string{"<Property name=\"Representations\""} +
                (hasGround ? " number_of_elements=\"3\">" : " number_of_elements=\"2\">") + "<Proxy value=\"4\"/>" +
                (hasGround ? "<Proxy value=\"11\"/>" : "") + "<Proxy value=\"13\"/></Property>";
            replaceSceneProperty(scene, "<Property name=\"Representations\"", viewRepresentations);
            replaceSceneProperty(scene,
                                 "<Property name=\"TimeSources\"",
                                 R"xml(<Property name="TimeSources" number_of_elements="2">)xml"
                                 R"xml(<Proxy value="1"/><Proxy value="12"/></Property>)xml");
            const auto sources = requireSceneAnchor(scene, "<ProxyCollection name=\"sources\">");
            scene.insert(requireSceneAnchor(scene, "  </ProxyCollection>", sources),
                         "    <Item id=\"12\" name=\"SPH fluid\"/>\n");
            const auto representations = requireSceneAnchor(scene, "<ProxyCollection name=\"representations\">");
            scene.insert(requireSceneAnchor(scene, "  </ProxyCollection>", representations),
                         "    <Item id=\"13\" name=\"SPHFluidRepresentation\"/>\n");
            return scene;
        }

        /// Publishes complete text via a temporary sibling file and cleans up on failure.
        /// @param path Destination file.
        /// @param text Complete file contents.
        void writeSceneFile(const std::filesystem::path& path, std::string_view text)
        {
            auto pending = path;
            pending += ".tmp";
            try
            {
                std::ofstream stream(pending, std::ios::binary);
                stream.exceptions(std::ios::badbit | std::ios::failbit);
                stream << text;
                stream.close();
                std::filesystem::rename(pending, path);
            }
            catch (...)
            {
                std::error_code ignored;
                std::filesystem::remove(pending, ignored);
                throw;
            }
        }
    } // namespace

    void writeSPHAnimationScene(const std::filesystem::path& visualizationDirectory)
    {
        const auto demDirectory = visualizationDirectory / "dem";
        const auto fluidDirectory = visualizationDirectory / "sph";
        const auto pairs = collectFramePairs(demDirectory, fluidDirectory);
        if (pairs.empty())
        {
            return;
        }

        const auto scenePath = visualizationDirectory / "scene.pvsm";
        const auto scene = makeCouplingScene(scenePath, AnimationLayout::Solver);
        // Both series use the same step names relative to their own directory.
        const auto series = formatSeries(pairs, "");
        writeSceneFile(demDirectory / "dem.vtkhdf.series", series);
        writeSceneFile(fluidDirectory / "sph.vtkhdf.series", series);
        writeSceneFile(scenePath, scene);
    }

    void writeSPHProjectAnimationScene(
        const std::filesystem::path& animationDirectory,
        const std::vector<std::pair<std::size_t, double>>& frameTimes)
    {
        if (frameTimes.empty())
        {
            return;
        }

        std::vector<FramePair> pairs;
        pairs.reserve(frameTimes.size());
        for (std::size_t index = 0; index < frameTimes.size(); ++index)
        {
            const auto [step, time] = frameTimes[index];
            if (!std::isfinite(time) || time < 0 ||
                (index > 0 && (step <= frameTimes[index - 1].first || time <= frameTimes[index - 1].second)))
            {
                throw std::runtime_error("Project animation steps and times must increase in recording order.");
            }
            auto name = animationFrameName(step, AnimationLayout::Project);
            if (!std::filesystem::is_regular_file(animationDirectory / name) ||
                !std::filesystem::is_regular_file(animationDirectory / "fluid" / name))
            {
                throw std::runtime_error("Missing DEM or SPH project animation frame at step " + std::to_string(step));
            }
            pairs.push_back({std::move(name), time});
        }

        const auto scene = makeCouplingScene(animationDirectory / "animation.pvsm", AnimationLayout::Project);
        writeSceneFile(animationDirectory / "dem.vtkhdf.series", formatSeries(pairs, ""));
        writeSceneFile(animationDirectory / "fluid.vtkhdf.series", formatSeries(pairs, "fluid/"));
        writeSceneFile(animationDirectory / "coupling.pvsm", scene);
    }
} // namespace fundem
