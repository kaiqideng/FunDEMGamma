/// @file sphFloatingBodyCpu.cpp

#include "geometry/types/myLevelsetGeometry.h"
#include "solver/SPHDEMSolverCpu.h"

#include <cstddef>
#include <iomanip>
#include <iostream>

namespace
{
    using namespace fundem;

    constexpr Real k_spacing = 0.02;
    constexpr Real k_gravity = 9.81;
    constexpr Real k_waterHeight = 0.12;
    constexpr Real k_timeStep = 0.0002;
    constexpr std::size_t k_stepCount = 250;
    constexpr std::size_t k_bodyIndex = 5;

    /// Adds a free three-dimensional block to a small hydrostatically initialized tank.
    class FloatingBodyCase final : public SPHDEMSolverCpu
    {
    public:
        /// Shares the fluid state owned by the validation driver.
        explicit FloatingBodyCase(SPHSolverCpu& fluid) noexcept : SPHDEMSolverCpu(fluid), fluid_(fluid)
        {
        }

        /// Sets up the fixed tank, floating body and water.
        void configure() override
        {
            setDomain({-0.25, -0.25, -0.14}, {0.25, 0.25, 0.35});
            setGravity({0, 0, -k_gravity});
            setTimeStep(k_timeStep);
            setOutputDirectory("sph-floating-body");
            setWallSamplingSpacing(k_spacing);
            addSteps(k_stepCount);

            ParticleMaterial material;
            material.setDensity(500);
            material.setYoungModulus(1.e8);
            material.setPoissonRatio(0.25);
            const int materialIndex = static_cast<int>(add(material));

            const int xWall = addWallGeometry({0.06, 0.24, 0.24});
            const int yWall = addWallGeometry({0.36, 0.06, 0.24});
            const int floor = addWallGeometry({0.36, 0.36, 0.06});
            addBody({0.15, 0, 0.12}, xWall, materialIndex, true);
            addBody({-0.15, 0, 0.12}, xWall, materialIndex, true);
            addBody({0, 0.15, 0.12}, yWall, materialIndex, true);
            addBody({0, -0.15, 0.12}, yWall, materialIndex, true);
            addBody({0, 0, -0.03}, floor, materialIndex, true);

            levelset::BoxParticle block({0.08, 0.08, 0.08});
            block.buildLevelsetGrid(0.01, 4, false);
            addBody({0, 0, 0.10}, add(block), materialIndex, false);

            SPHParameters parameters;
            parameters.spacing = k_spacing;
            parameters.smoothingLength = 1.3 * k_spacing;
            parameters.soundSpeed = 25;
            parameters.dynamicViscosity = 0.001;
            for (int z = 0; z < 6; ++z)
            {
                for (int y = 0; y < 12; ++y)
                {
                    for (int x = 0; x < 12; ++x)
                    {
                        if (x >= 4 && x < 8 && y >= 4 && y < 8 && z >= 3)
                        {
                            continue;
                        }
                        const Vec3 position{
                            -0.12 + (x + 0.5) * k_spacing, -0.12 + (y + 0.5) * k_spacing, (z + 0.5) * k_spacing};
                        SPHParticle particle(position, parameters);
                        // The case sets a positive numerical acoustic speed.
                        particle.setDensity(parameters.referenceDensity *
                                            (1 + k_gravity * (k_waterHeight - position.z) /
                                                     (parameters.soundSpeed * parameters.soundSpeed)));
                        fluid_.addParticle(particle);
                    }
                }
            }
        }

        /// Writes the body heave, wet force and mean fluid elevation as CSV.
        void writeSample() const
        {
            const auto& body = bodies().host(k_bodyIndex);
            Real meanFluidHeight = 0;
            for (std::size_t index = 0; index < fluid_.particles().size(); ++index)
            {
                meanFluidHeight += fluid_.particles().host(index).position().z;
            }
            // configure fills the fluid tank with a nonempty particle set.
            meanFluidHeight /= static_cast<Real>(fluid_.particles().size());
            std::cout << stepIndex() << ',' << time() << ',' << body.position().z << ',' << body.velocity().z << ','
                      << levelSetForces()[k_bodyIndex].z << ',' << meanFluidHeight << '\n';
        }

    private:
        /// Stores the sampled level-set geometry of a fixed tank wall.
        int addWallGeometry(const Vec3& dimensions)
        {
            levelset::BoxWall wall(dimensions);
            wall.buildLevelsetGrid(0.01, 4, true);
            return add(wall);
        }

        /// Adds a native rigid-body state for the selected level-set geometry.
        void addBody(const Vec3& position, int geometryIndex, int materialIndex, bool fixed)
        {
            LevelSetParticle body;
            body.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex, materialIndex);
            body.setPosition(position);
            if (fixed)
            {
                body.setInfiniteMass();
            }
            add(body);
        }

        SPHSolverCpu& fluid_; ///< Fluid particle state.
    };
} // namespace

/// Runs a short moving-body case and prints coupled trajectories.
int main()
{
    SPHSolverCpu fluid;
    FloatingBodyCase tank(fluid);
    tank.configure();
    tank.initialize();
    std::cout << std::setprecision(12) << "step,time_s,body_z_m,body_vz_m_s,wet_fz_n,mean_fluid_z_m\n";
    tank.writeSample();
    for (std::size_t index = 0; index < k_stepCount; ++index)
    {
        tank.step();
        if ((index + 1) % 25 == 0)
        {
            tank.writeSample();
        }
    }
    tank.finalize();
}
