/// @file waterImpactSquareColumn.cpp
#include "sph/example/boxWallBand.h"
#include "sph/solver/SPHDEMSolver.h"

#include <array>
#include <charconv>
#include <cstddef>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace
{
    using namespace fundem;

    // Parameters from FunDEM's damBreakSquareColumn.fundem.json.
    constexpr Real k_spacing{0.01};
    constexpr Real k_smoothingLength{0.013};
    constexpr Real k_referenceDensity{1000};
    constexpr Real k_soundSpeed{24.26107994298687};
    constexpr Real k_dynamicViscosity{0.001};
    constexpr Real k_timeStep{2e-5};
    constexpr std::size_t k_totalSteps{150'000};
    constexpr std::size_t k_outputInterval{2500};
    constexpr std::size_t k_fluidParticleCount{80'376};
    constexpr int k_defaultCpuThreadCount{8};
    constexpr int k_sdfGridPadding{3};
    constexpr Vec3 k_tankDimensions{1.60, 0.61, 0.75};
    constexpr Vec3 k_tankCenter{0.80, 0.305, 0.375};
    constexpr Vec3 k_columnDimensions{0.12, 0.12, 0.75};
    constexpr Vec3 k_columnCenter{0.96, 0.30, 0.375};
    constexpr Real k_wallDepth{2 * k_smoothingLength};
    static_assert(k_wallDepth < k_sdfGridPadding * k_spacing);

    /// One water block indexed on the original one-based inclusive FunDEM lattice.
    struct FluidBlock
    {
        std::array<int, 3> first_; ///< First lattice index along each axis.
        std::array<int, 3> last_;  ///< Last lattice index along each axis.
    };

    constexpr std::array<FluidBlock, 5> k_fluidBlocks{{
        {{1, 1, 1}, {40, 61, 30}},     // Reservoir
        {{41, 1, 1}, {90, 61, 1}},     // Upstream wet bed
        {{103, 1, 1}, {160, 61, 1}},   // Downstream wet bed
        {{91, 1, 1}, {102, 24, 1}},    // Front of the column
        {{91, 37, 1}, {102, 61, 1}},   // Back of the column
    }};

    /// Builds the original closed-tank dam-break geometry and the five initial water blocks.
    class WaterImpactSquareColumn final : public SPHDEMSolver
    {
    public:
        /// Selects the run length, CPU concurrency or GPU execution, and kernel correction.
        WaterImpactSquareColumn(std::size_t stepCount, std::optional<int> cpuThreadCount,
                                KernelCorrection kernelCorrection)
            : stepCount_(stepCount), cpuThreadCount_(cpuThreadCount), kernelCorrection_(kernelCorrection)
        {
        }

        /// Configures the original physical model and couples both fixed DEM bodies to SPH.
        void configure() override
        {
            const Vec3 domainPadding{k_sdfGridPadding * k_spacing};
            const Vec3 domainMinimum = -domainPadding;
            const Vec3 domainMaximum = k_tankDimensions + domainPadding;
            if (cpuThreadCount_)
            {
                setExecutionCpu(*cpuThreadCount_);
            }
            else
            {
                setExecutionGpu(0);
            }
            setDomain(domainMinimum, domainMaximum);
            setGravity({0, 0, -9.81});
            setTimeStep(k_timeStep);
            setWallSampling({}, k_spacing);
            setAnimationOutputIntervalSteps(k_outputInterval);
            setWallLoadOutputEnabled(true);
            addSteps(stepCount_);

            const FluidProperties water{k_spacing, k_smoothingLength, k_referenceDensity, k_soundSpeed,
                                         k_dynamicViscosity};
            // FunDEM software sets its design velocity to one tenth of its configured sound speed.
            setFluidConfig({domainMinimum, domainMaximum, water, k_soundSpeed / 10, kernelCorrection_});

            ParticleMaterial wallMaterial;
            wallMaterial.setDensity(1);
            wallMaterial.setYoungModulus(1e9);
            wallMaterial.setPoissonRatio(0.25);
            const auto materialIndex = static_cast<int>(add(wallMaterial));

            example::BoxWallBand tank{k_tankDimensions, true, k_wallDepth};
            tank.buildLevelsetGrid(k_spacing, k_sdfGridPadding);
            addFixedWall(tank, k_tankCenter, materialIndex);

            example::BoxWallBand column{k_columnDimensions, false, k_wallDepth};
            column.buildLevelsetGrid(k_spacing, k_sdfGridPadding);
            addFixedWall(column, k_columnCenter, materialIndex);

            for (const auto& block : k_fluidBlocks)
            {
                addWaterBlock(block);
            }
        }

    private:
        /// Adds one fixed LevelSet body and binds it as an SPH wall.
        void addFixedWall(const GeometryInput& shape, const Vec3& center, int materialIndex)
        {
            const int geometryIndex = add(shape);
            LevelSetParticle particle;
            particle.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex,
                                                          materialIndex);
            particle.setInfiniteMass();
            particle.setPosition(center);
            bindLevelSetWall(add(particle));
        }

        /// Imports a water block in the original x-fastest lattice order.
        void addWaterBlock(const FluidBlock& block)
        {
            constexpr Real k_particleMass = k_referenceDensity * k_spacing * k_spacing * k_spacing;
            for (int z = block.first_[2]; z <= block.last_[2]; ++z)
            {
                for (int y = block.first_[1]; y <= block.last_[1]; ++y)
                {
                    for (int x = block.first_[0]; x <= block.last_[0]; ++x)
                    {
                        const Vec3 position = k_spacing * Vec3{x - 0.5, y - 0.5, z - 0.5};
                        add(FluidParticleInput{position, {}, k_particleMass, k_referenceDensity, std::nullopt});
                    }
                }
            }
        }

        std::size_t stepCount_; ///< Requested number of DEM steps.
        std::optional<int> cpuThreadCount_; ///< Host worker count. An empty value selects GPU 0.
        KernelCorrection kernelCorrection_; ///< Selected SPH kernel correction.
    };

    /// Parses a positive simulation command-line setting.
    /// @tparam t_integer Integral type of the requested setting.
    /// @param text Complete decimal command-line argument.
    template <class t_integer>
    t_integer parsePositiveInteger(std::string_view text)
    {
        t_integer value{};
        const auto* end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, value);
        if (result.ec != std::errc{} || result.ptr != end || value <= 0)
        {
            throw std::invalid_argument("Step and CPU thread counts must be positive integers.");
        }
        return value;
    }

    /// Parses the optional fluid kernel correction from its lower-case command-line name.
    /// @param text Command-line argument naming the correction.
    /// @return The selected fluid kernel correction.
    KernelCorrection parseKernelCorrection(std::string_view text)
    {
        if (text == "none")
        {
            return KernelCorrection::None;
        }
        if (text == "linear")
        {
            return KernelCorrection::Linear;
        }
        throw std::invalid_argument("Kernel correction must be 'none' or 'linear'.");
    }
} // namespace

/// Runs the square-column case with optional step count, execution selection and kernel correction.
int main(int argc, char* argv[])
{
    if (argc > 4)
    {
        std::cerr << "Usage: sphWaterImpactSquareColumn [steps] [cpuThreads|gpu] [none|linear]\n";
        return 1;
    }

    try
    {
        const auto steps = argc >= 2 ? parsePositiveInteger<std::size_t>(argv[1]) : k_totalSteps;
        std::optional<int> threads = k_defaultCpuThreadCount;
        if (argc >= 3)
        {
            if (std::string_view(argv[2]) == "gpu")
            {
                threads.reset();
            }
            else
            {
                threads = parsePositiveInteger<int>(argv[2]);
            }
        }
        const auto correction = argc == 4 ? parseKernelCorrection(argv[3]) : KernelCorrection::None;
        WaterImpactSquareColumn solver(steps, threads, correction);
        solver.configure();
        solver.run();
        const auto& result = solver.result();
        if (result.fluid_.size() != k_fluidParticleCount)
        {
            throw std::runtime_error("The square-column example did not retain the original fluid population.");
        }
        std::cout << "Completed " << steps << " DEM steps with " << result.fluid_.size()
                  << " fluid particles. Accepted SPH time " << result.acceptedTime_ << " s.\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
