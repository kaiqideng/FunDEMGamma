/// @file ParaViewOutput.h
#pragma once

#include "math/Vec3.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <string>
#include <string_view>
#include <vector>

namespace fundem
{
    /// Writes a ParaView 6.1 scene for all committed VTKHDF frames in the animation directory.
    inline void writeAnimationScene(const std::filesystem::path& animationDirectory,
                                    const Vec3& minimumBoundary, const Vec3& maximumBoundary, bool hasLevelSetParticles)
    {
        std::vector<std::string> frameNames;
        if (std::filesystem::is_directory(animationDirectory))
        {
            for (const auto& entry : std::filesystem::directory_iterator(animationDirectory))
            {
                const auto name = entry.path().filename().string();
                if (name.size() >= 30 && name.compare(0, 11, "frame_step_") == 0 &&
                    name.compare(name.size() - 7, 7, ".vtkhdf") == 0 && entry.is_regular_file() &&
                    std::all_of(name.begin() + 11, name.end() - 7, [](char c) { return c >= '0' && c <= '9'; }))
                {
                    frameNames.push_back(name);
                }
            }
        }
        if (frameNames.empty())
        {
            return;
        }
        std::sort(frameNames.begin(), frameNames.end(), [](const std::string& first, const std::string& second)
        {
            // Step numbers are zero-padded to at least twelve digits.
            return first.size() == second.size() ? first < second : first.size() < second.size();
        });

        auto directory = std::filesystem::absolute(animationDirectory).generic_u8string();
#if !defined(_WIN32)
        // Windows ParaView can open a WSL output on a mounted Windows drive without UNC file locking.
        if (std::getenv("WSL_DISTRO_NAME") && directory.size() > 6 && directory.compare(0, 5, "/mnt/") == 0 &&
            directory[5] >= 'a' && directory[5] <= 'z' && directory[6] == '/')
        {
            directory = directory.substr(5, 1) + ':' + directory.substr(6);
        }
#endif

        constexpr std::string_view k_surfaceScript = R"py(
from math import atan2, degrees, sqrt
from vtkmodules.vtkCommonDataModel import vtkCompositeDataSet
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersCore import vtkAppendPolyData, vtkGlyph3D
from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
from vtkmodules.vtkFiltersSources import vtkSphereSource

def named_blocks(dataset):
    key = vtkCompositeDataSet.NAME()
    return {dataset.GetMetaData(i).Get(key): dataset.GetBlock(i)
            for i in range(dataset.GetNumberOfBlocks())}

particles = named_blocks(self.GetInputDataObject(0, 0))
surfaces = vtkAppendPolyData()
spheres = particles.get("spheres")
if spheres and spheres.GetNumberOfPoints():
    unit_sphere = vtkSphereSource()
    unit_sphere.SetRadius(1)
    unit_sphere.SetThetaResolution(16)
    unit_sphere.SetPhiResolution(12)
    glyphs = vtkGlyph3D()
    glyphs.SetInputData(spheres)
    glyphs.SetSourceConnection(unit_sphere.GetOutputPort())
    glyphs.SetInputArrayToProcess(0, 0, 0, 0, "radius")
    glyphs.SetScaleModeToScaleByScalar()
    glyphs.OrientOff()
    glyphs.Update()
    surfaces.AddInputData(glyphs.GetOutput())

level_sets = particles.get("level_sets")
if level_sets and level_sets.GetNumberOfPoints():
    shapes = named_blocks(self.GetInputDataObject(0, 1))
    geometry_ids = level_sets.GetPointData().GetArray("geometry_id")
    orientations = level_sets.GetPointData().GetArray("orientation")
    for row in range(level_sets.GetNumberOfPoints()):
        geometry_id = int(geometry_ids.GetTuple1(row))
        pose = vtkTransform()
        pose.Translate(*level_sets.GetPoint(row))
        w, x, y, z = orientations.GetTuple4(row)
        axis_length = sqrt(x*x + y*y + z*z)
        if axis_length > 0:
            pose.RotateWXYZ(degrees(2*atan2(axis_length, w)), x/axis_length, y/axis_length, z/axis_length)
        world_surface = vtkTransformPolyDataFilter()
        world_surface.SetInputData(shapes["geometry_" + str(geometry_id)])
        world_surface.SetTransform(pose)
        world_surface.Update()
        surfaces.AddInputData(world_surface.GetOutput())

output = self.GetOutputDataObject(0)
output.Initialize()
if surfaces.GetNumberOfInputConnections(0):
    surfaces.Update()
    output.ShallowCopy(surfaces.GetOutput())
)py";

        const Vec3 extent = maximumBoundary - minimumBoundary;
        const Vec3 center = minimumBoundary + extent * 0.5;
        const Real length = std::max({extent.x, extent.y, extent.z, Real{1.e-6}});
        const Vec3 camera = center + Vec3{0.8, -1.3, 0.65} * length;
        const auto path = animationDirectory / "animation.pvsm";
        const auto pendingPath = animationDirectory / "animation.pvsm.tmp";
        try
        {
            std::ofstream scene(pendingPath);
            scene.exceptions(std::ios::badbit | std::ios::failbit);
            scene.imbue(std::locale::classic());
            scene << std::setprecision(17);

            const auto writeAttribute = [&](std::string_view text)
            {
                for (char c : text)
                {
                    switch (c)
                    {
                    case '&': scene << "&amp;"; break;
                    case '<': scene << "&lt;"; break;
                    case '"': scene << "&quot;"; break;
                    case '\n': scene << "&#10;"; break;
                    case '\r': scene << "&#13;"; break;
                    case '\t': scene << "&#9;"; break;
                    default: scene << c; break;
                    }
                }
            };

            scene << R"xml(<GenericParaViewApplication>
<ServerManagerState version="6.1.0">
  <Proxy group="sources" type="HDFReader" id="1" servers="1">
    <Property name="FileName" number_of_elements=")xml" << frameNames.size() << "\">\n";
            for (std::size_t index = 0; index < frameNames.size(); ++index)
            {
                scene << "      <Element index=\"" << index << "\" value=\"";
                writeAttribute(directory + '/' + frameNames[index]);
                scene << "\"/>\n";
            }
            scene << "    </Property>\n  </Proxy>\n";
            if (hasLevelSetParticles)
            {
                scene << R"xml(  <Proxy group="sources" type="HDFReader" id="2" servers="1">
    <Property name="FileName" number_of_elements="1">
      <Element index="0" value=")xml";
                writeAttribute(directory + "/geometry.vtkhdf");
                scene << "\"/>\n    </Property>\n  </Proxy>\n";
            }

            scene << R"xml(  <Proxy group="filters" type="ProgrammableFilter" id="3" servers="1">
    <Property name="Input" number_of_elements=")xml" << (hasLevelSetParticles ? 2 : 1) << "\">\n"
                  << "      <Proxy value=\"1\" output_port=\"0\"/>\n";
            if (hasLevelSetParticles)
            {
                scene << "      <Proxy value=\"2\" output_port=\"0\"/>\n";
            }
            scene << R"xml(    </Property>
    <Property name="OutputDataSetType" number_of_elements="1"><Element index="0" value="0"/></Property>
    <Property name="Script" number_of_elements="1"><Element index="0" value=")xml";
            writeAttribute(k_surfaceScript);
            scene << R"xml("/></Property>
  </Proxy>
  <Proxy group="representations" type="GeometryRepresentation" id="4" servers="21">
    <Property name="Input" number_of_elements="1"><Proxy value="3" output_port="0"/></Property>
    <Property name="Visibility" number_of_elements="1"><Element index="0" value="1"/></Property>
    <Property name="Representation" number_of_elements="1"><Element index="0" value="Surface"/></Property>
    <Property name="DiffuseColor" number_of_elements="3">
      <Element index="0" value="0.90"/><Element index="1" value="0.52"/><Element index="2" value="0.30"/>
    </Property>
  </Proxy>
  <Proxy group="views" type="RenderView" id="5" servers="21">
    <Property name="Representations" number_of_elements="1"><Proxy value="4"/></Property>
    <Property name="CameraParallelProjection" number_of_elements="1"><Element index="0" value="1"/></Property>
    <Property name="CameraViewUp" number_of_elements="3">
      <Element index="0" value="0"/><Element index="1" value="0"/><Element index="2" value="1"/>
    </Property>
)xml";
            const auto writeViewVector = [&](const char* name, const Vec3& value)
            {
                scene << "    <Property name=\"" << name << "\" number_of_elements=\"3\">"
                      << "<Element index=\"0\" value=\"" << value.x << "\"/>"
                      << "<Element index=\"1\" value=\"" << value.y << "\"/>"
                      << "<Element index=\"2\" value=\"" << value.z << "\"/></Property>\n";
            };
            writeViewVector("CameraPosition", camera);
            writeViewVector("CameraFocalPoint", center);
            writeViewVector("CenterOfRotation", center);
            scene << "    <Property name=\"CameraParallelScale\" number_of_elements=\"1\">"
                  << "<Element index=\"0\" value=\"" << length * 0.65 << "\"/></Property>\n";
            scene << R"xml(  </Proxy>
  <Proxy group="misc" type="ViewLayout" id="6" servers="20">
    <Layout number_of_elements="1"><Item direction="0" fraction="0.5" view="5"/></Layout>
  </Proxy>
  <Proxy group="misc" type="TimeKeeper" id="7" servers="16">
    <Property name="TimeSources" number_of_elements="1"><Proxy value="1"/></Property>
    <Property name="Views" number_of_elements="1"><Proxy value="5"/></Property>
  </Proxy>
  <Proxy group="animation" type="AnimationScene" id="8" servers="16">
    <Property name="TimeKeeper" number_of_elements="1"><Proxy value="7"/></Property>
    <Property name="ViewModules" number_of_elements="1"><Proxy value="5"/></Property>
    <Property name="Cues" number_of_elements="1"><Proxy value="9"/></Property>
    <Property name="PlayMode" number_of_elements="1"><Element index="0" value="2"/></Property>
  </Proxy>
  <Proxy group="animation" type="TimeAnimationCue" id="9" servers="16">
    <Property name="AnimatedProxy" number_of_elements="1"><Proxy value="7"/></Property>
    <Property name="AnimatedPropertyName" number_of_elements="1"><Element index="0" value="Time"/></Property>
    <Property name="UseAnimationTime" number_of_elements="1"><Element index="0" value="1"/></Property>
  </Proxy>
  <ProxyCollection name="sources">
    <Item id="1" name="Animation frames"/>
)xml";
            if (hasLevelSetParticles)
            {
                scene << "    <Item id=\"2\" name=\"Geometry library\"/>\n";
            }
            scene << R"xml(    <Item id="3" name="Particle surfaces"/>
  </ProxyCollection>
  <ProxyCollection name="representations"><Item id="4" name="ParticleRepresentation"/></ProxyCollection>
  <ProxyCollection name="views"><Item id="5" name="RenderView1"/></ProxyCollection>
  <ProxyCollection name="layouts"><Item id="6" name="Layout #1"/></ProxyCollection>
  <ProxyCollection name="timekeeper"><Item id="7" name="TimeKeeper1"/></ProxyCollection>
  <ProxyCollection name="animation"><Item id="8" name="AnimationScene1"/><Item id="9" name="TimeAnimationCue1"/></ProxyCollection>
</ServerManagerState>
</GenericParaViewApplication>
)xml";
            scene.close();
            std::filesystem::rename(pendingPath, path);
        }
        catch (...)
        {
            std::error_code ignored;
            std::filesystem::remove(pendingPath, ignored);
            throw;
        }
    }
} // namespace fundem
