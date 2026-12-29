/// @file sphereBounce.cpp
#include "geometry/types/myLevelsetGeometry.h"
#include "solver/DEMSolver.h"

#include <filesystem>
#include <iostream>

namespace
{
    using namespace fundem;

    class SphereBounce final : public DEMSolver
    {
    public:
        /// Sets the animation output directory.
        explicit SphereBounce(const std::filesystem::path& outputDirectory)
        {
            setOutputDirectory(outputDirectory.string());
        }

        /// Configures one elastic sphere above the fixed plane at z = 0.
        void configure() override
        {
            constexpr Real k_radius = 0.005;
            constexpr Real k_density = 2500;
            constexpr Real k_collisionTime = 0.005;
            constexpr Real k_collisionAngularFrequency = k_pi / k_collisionTime;
            constexpr Real k_sphereMass = (4 * k_pi / 3) * k_radius * k_radius * k_radius * k_density;
            constexpr Real k_normalStiffness =
                0.5 * k_sphereMass * k_collisionAngularFrequency * k_collisionAngularFrequency;

            setExecutionCpu(1);
            setDomain({}, {0.5, 0.5, 0.5});
            setGravity({0, 0, -9.81});
            setTimeStep(k_collisionTime / 50);
            addSteps(20000);
            setAnimationOutputIntervalSteps(50);

            ParticleMaterial material;
            material.setDensity(k_density);
            material.setYoungModulus(1.e7);
            material.setPoissonRatio(0.25);
            const int materialIndex = static_cast<int>(add(material));

            LinearContactMaterial contactMaterial;
            contactMaterial.setParticleMaterialIndices(particleMaterials(), materialIndex, materialIndex);
            contactMaterial.setNormalStiffness(k_normalStiffness);
            contactMaterial.setStiffnessEnabled(true);
            add(contactMaterial);

            Sphere sphere;
            sphere.setRadiusAndParticleMaterialIndex(particleMaterials(), k_radius, materialIndex);
            sphere.setPosition({0.25, 0.25, 0.5});
            add(sphere);

            levelset::PlaneWall plane(Vec3::unitZ(), 0.5);
            plane.buildLevelsetGrid(Real{0.02});
            const int geometryIndex = add(plane);
            LevelSetParticle wall;
            wall.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex, materialIndex);
            wall.setPosition({0.25, 0.25, 0});
            add(wall);
        }
    };
} // namespace

/// Runs the sphere rebound and writes the animation to the requested directory.
int main(int argc, char** argv)
{
    if (argc != 1 && argc != 2)
    {
        std::cerr << "Usage: sphereBounce [OUTPUT_DIRECTORY]\n";
        return 1;
    }

    const auto tutorialDirectory = std::filesystem::absolute(argv[0]).parent_path();
    const auto outputDirectory = argc == 1 ? tutorialDirectory / "sphereBounce-output"
                                           : std::filesystem::absolute(argv[1]);
    std::cout << "ParaView scene: " << (outputDirectory / "visualization" / "scene.pvsm") << std::endl;
    SphereBounce solver(outputDirectory);
    solver.configure();
    solver.run();
}
