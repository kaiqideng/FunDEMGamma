/// @file sphStaticWaterTankCpu.cpp

#include "geometry/types/myLevelsetGeometry.h"
#include "solver/SPHDEMSolverCpu.h"

#include <array>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
    using namespace fundem;

    constexpr Real k_timeStep = 2.e-5;
    constexpr Real k_gravity = 9.81;
    constexpr Real k_waterDensity = 1000;
    constexpr Real k_forceReference = 0.5 * k_waterDensity * k_gravity * 0.4 * 0.3 * 0.3;
    constexpr Real k_floorMomentReference = 17.658;

    /// Rebuilds the archived 0.4 m square tank using the CPU coupling API.
    class WaterTank final : public SPHDEMSolverCpu
    {
    public:
        /// Sets the particle resolution and the requested number of DEM steps for this run.
        WaterTank(SPHSolverCpu& fluid, bool fine, std::size_t steps) noexcept
            : SPHDEMSolverCpu(fluid), fluid_(fluid), fine_(fine), steps_(steps)
        {
        }

        /// Adds the five fixed level-set walls and the initially uncompressed water column.
        void configure() override
        {
            setDomain({-0.35, -0.35, -0.16}, {0.35, 0.35, 0.52});
            setGravity({0, 0, -k_gravity});
            setTimeStep(k_timeStep);
            setOutputDirectory(fine_ ? "sph-static-water-10mm" : "sph-static-water-20mm");
            addSteps(steps_);

            ParticleMaterial material;
            material.setDensity(1);
            material.setYoungModulus(1.e9);
            material.setPoissonRatio(0.25);
            const int materialIndex = static_cast<int>(add(material));

            const std::array<Vec3, 3> dimensions{
                Vec3{0.06, 0.40, 0.40}, Vec3{0.52, 0.06, 0.40}, Vec3{0.52, 0.52, 0.06}};
            std::array<int, 3> geometryIndices{};
            for (std::size_t index = 0; index < dimensions.size(); ++index)
            {
                levelset::BoxWall box(dimensions[index]);
                box.buildLevelsetGrid(0.01, 4, true);
                geometryIndices[index] = add(box);
            }

            const std::array<Vec3, 5> centers{Vec3{0.23, 0, 0.20},
                                              Vec3{-0.23, 0, 0.20},
                                              Vec3{0, 0.23, 0.20},
                                              Vec3{0, -0.23, 0.20},
                                              Vec3{0, 0, -0.03}};
            const std::array<std::size_t, 5> geometryByWall{0, 0, 1, 1, 2};
            for (std::size_t index = 0; index < centers.size(); ++index)
            {
                LevelSetParticle wall;
                wall.setGeometryAndParticleMaterialIndices(
                    geometries(), particleMaterials(), geometryIndices[geometryByWall[index]], materialIndex);
                wall.setInfiniteMass();
                wall.setPosition(centers[index]);
                add(wall);
            }

            SPHParameters parameters;
            parameters.spacing = fine_ ? 0.01 : 0.02;
            parameters.smoothingLength = 1.3 * parameters.spacing;
            parameters.soundSpeed = 25;
            parameters.dynamicViscosity = 0.001;
            parameters.referenceDensity = k_waterDensity;
            setWallSamplingSpacing(parameters.spacing);

            const int horizontalCount = fine_ ? 40 : 20;
            const int verticalCount = fine_ ? 30 : 15;
            for (int z = 0; z < verticalCount; ++z)
            {
                for (int y = 0; y < horizontalCount; ++y)
                {
                    for (int x = 0; x < horizontalCount; ++x)
                    {
                        const Vec3 position{-0.20 + (x + 0.5) * parameters.spacing,
                                            -0.20 + (y + 0.5) * parameters.spacing,
                                            (z + 0.5) * parameters.spacing};
                        fluid_.addParticle(SPHParticle(position, parameters));
                    }
                }
            }
        }

        /// Writes the positive-x wall load and the number of fluid centers outside the tank interior.
        void writeSample() const
        {
            std::size_t outsideCount = 0;
            for (std::size_t index = 0; index < fluid_.particles().size(); ++index)
            {
                const Vec3 position = fluid_.particles().host(index).position();
                if (position.x < -0.20 || position.x > 0.20 || position.y < -0.20 || position.y > 0.20 ||
                    position.z < 0 || position.z > 0.40)
                {
                    ++outsideCount;
                }
            }
            const Real forceX = levelSetForces()[0].x;
            const Real floorMomentY = levelSetTorques()[0].y + 0.20 * forceX;
            std::cout << stepIndex() << ',' << time() << ',' << forceX << ',' << floorMomentY << ',' << outsideCount
                      << ',' << k_forceReference << ',' << k_floorMomentReference << '\n';
        }

    private:
        SPHSolverCpu& fluid_; ///< Fluid particle state.
        bool fine_; ///< True for the 10 mm archived configuration.
        std::size_t steps_; ///< Number of native DEM intervals.
    };
} // namespace

/// Runs the 20 mm or 10 mm archived tank and prints force and torque as CSV.
int main(int argc, char* argv[])
{
    try
    {
        const std::string resolution = argc > 1 ? argv[1] : "20";
        const std::size_t steps = argc > 2 ? std::stoull(argv[2]) : 50000;
        if (argc > 3 || (resolution != "10" && resolution != "20") || steps == 0 ||
            (argc == 3 && std::string(argv[2]).find_first_not_of("0123456789") != std::string::npos))
        {
            throw std::invalid_argument("Usage: sphStaticWaterTankCpu [10|20] [positive step count]");
        }

        SPHSolverCpu fluid;
        WaterTank tank(fluid, resolution == "10", steps);
        tank.configure();
        tank.initialize();
        std::cout << std::setprecision(12)
                  << "step,time_s,wall_fx_n,wall_my_floor_nm,outside,hydrostatic_fx_n,hydrostatic_my_floor_nm\n";
        tank.writeSample();
        for (std::size_t index = 0; index < steps; ++index)
        {
            tank.step();
            if ((index + 1) % 500 == 0 || index + 1 == steps)
            {
                tank.writeSample();
            }
        }
        tank.finalize();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
