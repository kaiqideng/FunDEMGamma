/// @file gombocDrop.cpp
#include "geometry/types/myLevelsetGeometry.h"
#include "solver/DEMSolver.h"

#include <charconv>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace
{
    using namespace fundem;

    constexpr std::size_t k_stepCount = 2400000;

    /// Sets up the Gömböc and the fixed floor from FunDEMSoftware Example 1.
    class GombocDrop final : public DEMSolver
    {
    public:
        /// Sets the OBJ path, output directory and number of steps for this run.
        GombocDrop(const std::filesystem::path& outputDirectory, const char* objPath, std::size_t stepCount)
            : objPath_(objPath), stepCount_(stepCount)
        {
            setOutputDirectory(outputDirectory.string());
        }

        /// Configures the free-boundary CPU run with the Example 1 release pose.
        void configure() override
        {
            setExecutionCpu(1);
            // The centered 1 m floor encloses both initial bounding spheres.
            // The software pads each side of this free domain by 5% of its span.
            constexpr Real k_domainHalfLength = 0.7778174593052023;
            setDomain({-k_domainHalfLength, -k_domainHalfLength, -k_domainHalfLength},
                      {k_domainHalfLength, k_domainHalfLength, k_domainHalfLength});
            setGravity({0, 0, -9.81});
            setTimeStep(5.e-5);
            setAnimationOutputIntervalSteps(1000);
            addSteps(stepCount_);

            ParticleMaterial ceramic;
            ceramic.setDensity(2400);
            ceramic.setYoungModulus(1.e9);
            ceramic.setPoissonRatio(0.25);
            const int ceramicIndex = static_cast<int>(add(ceramic));

            ParticleMaterial floorMaterial = ceramic;
            floorMaterial.setDensity(1);
            const int floorMaterialIndex = static_cast<int>(add(floorMaterial));

            LevelSetContactMaterial contact;
            contact.setParticleMaterialIndices(particleMaterials(), ceramicIndex, floorMaterialIndex);
            contact.setNormalStiffnessPerUnitArea(2.4e10);
            contact.setTangentialStiffnessPerUnitArea(7.1e9);
            contact.setTangentialFrictionCoefficient(0.1);
            contact.setRestitutionCoefficient(0.7);
            contact.setDashpotDampingEnabled(false);
            add(contact);

            levelset::TriangleMesh gombocGeometry;
            gombocGeometry.loadOBJ(objPath_);
            gombocGeometry.buildLevelsetGrid(Real{0.0023125});
            const int gombocGeometryIndex = add(gombocGeometry);
            LevelSetParticle gomboc;
            gomboc.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(),
                                                         gombocGeometryIndex, ceramicIndex);
            gomboc.setPosition({0, 0, 0.1});
            constexpr Vec3 k_templateAnglesDeg{-87.18868189999999, -52.54629959999999, -161.46232059999997};
            const auto rotationX = Quaternion::fromUnitAxisAngle(Vec3::unitX(), degreesToRadians(k_templateAnglesDeg.x));
            const auto rotationY = Quaternion::fromUnitAxisAngle(Vec3::unitY(), degreesToRadians(k_templateAnglesDeg.y));
            const auto rotationZ = Quaternion::fromUnitAxisAngle(Vec3::unitZ(), degreesToRadians(k_templateAnglesDeg.z));
            gomboc.setOrientation(rotationZ * rotationY * rotationX);
            add(gomboc);

            levelset::PlaneWall floorGeometry(Vec3::unitZ(), 1);
            floorGeometry.buildLevelsetGrid(Real{0.1}, 2);
            const int floorGeometryIndex = add(floorGeometry);
            LevelSetParticle floor;
            floor.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(),
                                                        floorGeometryIndex, floorMaterialIndex);
            add(floor);
        }

    private:
        std::string objPath_{};     ///< Source OBJ file for the Gömböc mesh.
        std::size_t stepCount_{0};  ///< Requested number of integration steps.
    };
} // namespace

/// Runs Tutorial 2, with an optional step count for a short trial.
int main(int argc, char** argv)
{
    if (argc != 1 && argc != 3 && argc != 4)
    {
        std::cerr << "Usage: gombocDrop [Gomboc.obj OUTPUT_DIRECTORY [STEPS]]\n";
        return 1;
    }

    try
    {
        std::size_t stepCount = k_stepCount;
        if (argc == 4)
        {
            const std::string_view stepArgument(argv[3]);
            const char* const argumentEnd = stepArgument.data() + stepArgument.size();
            const auto parsed = std::from_chars(stepArgument.data(), argumentEnd, stepCount);
            if (parsed.ec != std::errc{} || parsed.ptr != argumentEnd || stepCount == 0)
            {
                throw std::invalid_argument("STEPS must be a positive integer.");
            }
        }

        const auto tutorialDirectory = std::filesystem::absolute(argv[0]).parent_path();
        const std::string objPath = argc == 1 ? (tutorialDirectory / "Gomboc.obj").string() : argv[1];
        const auto outputDirectory = argc == 1 ? tutorialDirectory / "gombocDrop-output"
                                               : std::filesystem::absolute(argv[2]);
        std::cout << "Animation output: " << (outputDirectory / "animation") << std::endl;
        GombocDrop solver(outputDirectory, objPath.c_str(), stepCount);
        solver.configure();
        solver.run();
        std::cout << "Completed " << stepCount << " CPU steps.\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "Gömböc drop: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
