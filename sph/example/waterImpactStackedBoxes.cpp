/// @file waterImpactStackedBoxes.cpp
#include "data/CudaStatus.h"
#include "geometry/types/myLevelsetGeometry.h"
#include "sph/example/boxWallBand.h"
#include "sph/solver/SPHDEMSolver.h"

#include <array>
#include <charconv>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

namespace
{
    using namespace fundem;

    // Flume, initial water height and cube arrangement from Canelas et al., Configuration II.
    constexpr Vec3 k_tankDimensions{8, 0.70, 0.70};
    constexpr Real k_gatePosition{4.50};
    constexpr Real k_waterHeight{0.40};
    constexpr Real k_boxLength{0.15};
    constexpr Real k_boxDensity{800};
    constexpr Real k_boxFront{k_gatePosition + 1.70};
    constexpr std::size_t k_boxCount{3};

    constexpr Real k_gravity{9.81};
    constexpr Real k_spacing{0.025};
    constexpr Real k_smoothingLength{0.0325};
    constexpr Real k_soundSpeed{40};
    constexpr Real k_density{1000};
    constexpr Real k_viscosity{0.001};
    constexpr Real k_boxSurfaceSpacing{0.0125};
    constexpr Real k_wallDepth{2 * k_smoothingLength};
    constexpr int k_sdfGridPadding{3};
    constexpr Real k_timeStep{5e-5};
    constexpr std::size_t k_steps{32'000};
    constexpr std::size_t k_frameInterval{400};
    constexpr std::size_t k_motionInterval{100};
    constexpr int k_cpuThreads{8};
    constexpr int k_reservoirX{180};
    constexpr int k_reservoirY{28};
    constexpr int k_reservoirZ{16};
    constexpr std::size_t k_fluidCount{k_reservoirX * k_reservoirY * k_reservoirZ};
    static_assert(k_wallDepth < k_sdfGridPadding * k_spacing);

    /// One sampled endpoint of a freely moving box.
    struct BoxMotion
    {
        std::size_t step_; ///< Completed DEM step.
        Real time_; ///< DEM time [s].
        std::size_t boxIndex_; ///< Initial stack position in bottom-to-top order.
        Vec3 position_; ///< Box centroid in world coordinates [m].
        Vec3 velocity_; ///< Centroid velocity [m/s].
        Quaternion orientation_; ///< Body-to-world rotation.
        Vec3 fluidForce_; ///< Last accepted SPH force on the box [N].
    };

    /// Runs a three-dimensional dam break against three independent mobile cubes.
    class WaterImpactStackedBoxes final : public SPHDEMSolver
    {
    public:
        /// Selects the simulated step count and either host workers or GPU 0.
        WaterImpactStackedBoxes(std::size_t steps, std::optional<int> cpuThreadCount)
            : steps_(steps), cpuThreadCount_(cpuThreadCount)
        {
        }

        /// Sets the fixed flume, three mobile boxes, and the upstream water column.
        void configure() override
        {
            const Vec3 padding{k_sdfGridPadding * k_spacing};
            if (cpuThreadCount_)
            {
                setExecutionCpu(*cpuThreadCount_);
            }
            else
            {
                setExecutionGpu(0);
            }
            setDomain(-padding, k_tankDimensions + padding);
            setGravity({0, 0, -k_gravity});
            setTimeStep(k_timeStep);
            setWallSampling({}, k_spacing);
            setAnimationOutputIntervalSteps(k_frameInterval);
            setWallLoadOutputEnabled(true);
            setFluidConfig({-padding, k_tankDimensions + padding,
                            {k_spacing, k_smoothingLength, k_density, k_soundSpeed, k_viscosity},
                            2, KernelCorrection::Linear});
            addSteps(steps_);

            ParticleMaterial tankMaterial;
            tankMaterial.setDensity(7800);
            tankMaterial.setYoungModulus(200e9);
            tankMaterial.setPoissonRatio(0.30);
            const int tankMaterialIndex = static_cast<int>(add(tankMaterial));

            ParticleMaterial boxMaterial;
            boxMaterial.setDensity(k_boxDensity);
            boxMaterial.setYoungModulus(3e9);
            boxMaterial.setPoissonRatio(0.30);
            const int boxMaterialIndex = static_cast<int>(add(boxMaterial));
            addContactLaw(tankMaterialIndex, boxMaterialIndex, 0.35);
            addContactLaw(boxMaterialIndex, boxMaterialIndex, 0.45);

            example::BoxWallBand tank(k_tankDimensions, true, k_wallDepth);
            tank.buildLevelsetGrid(k_spacing, k_sdfGridPadding);
            const int tankGeometry = add(tank);
            LevelSetParticle tankBody;
            tankBody.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), tankGeometry,
                                                          tankMaterialIndex);
            tankBody.setInfiniteMass();
            tankBody.setPosition(0.5 * k_tankDimensions);
            bindLevelSetWall(add(tankBody));

            levelset::BoxParticle box{Vec3{k_boxLength}};
            box.setTargetSurfaceSpacing(k_boxSurfaceSpacing);
            box.buildLevelsetGrid(k_boxSurfaceSpacing, k_sdfGridPadding);
            const int boxGeometry = add(box);
            for (std::size_t index = 0; index < k_boxCount; ++index)
            {
                LevelSetParticle body;
                body.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(),
                                                           boxGeometry, boxMaterialIndex);
                body.setPosition({k_boxFront + 0.5 * k_boxLength, 0.5 * k_tankDimensions.y,
                                  (static_cast<Real>(index) + 0.5) * k_boxLength});
                boxRows_[index] = add(body);
                boxWallOwners_[index] = bindLevelSetWall(boxRows_[index]);
            }

            addWaterColumn();
        }

        /// Captures the initial pose after the coupling model has been initialized.
        void initialize() override
        {
            SPHDEMSolver::initialize();
            recordBoxMotion();
        }

        /// Exports the sampled poses and the most recently accepted fluid force on each box.
        void writeBoxMotion() const
        {
            const auto directory = std::filesystem::path(outputDirectory()) / "diagnostics";
            std::filesystem::create_directories(directory);
            const auto path = directory / "box_motion.csv";
            std::ofstream file(path);
            file << "step,time_s,box_id,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,qw,qx,qy,qz"
                 << ",sph_fx_n,sph_fy_n,sph_fz_n\n";
            file << std::setprecision(std::numeric_limits<Real>::max_digits10);
            for (const auto& row : motion_)
            {
                file << row.step_ << ',' << row.time_ << ',' << row.boxIndex_ + 1 << ','
                     << row.position_.x << ',' << row.position_.y << ',' << row.position_.z << ','
                     << row.velocity_.x << ',' << row.velocity_.y << ',' << row.velocity_.z << ','
                     << row.orientation_.w << ',' << row.orientation_.x << ','
                     << row.orientation_.y << ',' << row.orientation_.z << ','
                     << row.fluidForce_.x << ',' << row.fluidForce_.y << ',' << row.fluidForce_.z << '\n';
            }
            file.close();
            if (!file)
            {
                throw std::runtime_error("Could not write the stacked-box motion history.");
            }
        }

    protected:
        /// Advances the coupled solver and samples completed steps.
        void step() override
        {
            SPHDEMSolver::step();
            if (stepIndex() % k_motionInterval == 0 || stepIndex() == totalSteps())
            {
                recordBoxMotion();
            }
        }

    private:
        /// Sets the area-scaled contact law used by the LevelSet DEM particles.
        void addContactLaw(int firstMaterial, int secondMaterial, Real friction)
        {
            LevelSetContactMaterial contact;
            contact.setParticleMaterialIndices(particleMaterials(), firstMaterial, secondMaterial);
            contact.setNormalStiffnessPerUnitArea(2e8);
            contact.setTangentialStiffnessPerUnitArea(8e7);
            contact.setRestitutionCoefficient(0.40);
            contact.setTangentialFrictionCoefficient(friction);
            add(contact);
        }

        /// Releases the water column instantly at the gate plane with a hydrostatic initial density.
        void addWaterColumn()
        {
            constexpr Real k_mass = k_density * k_spacing * k_spacing * k_spacing;
            // The positive configured sound speed gives the linear WCSPH pressure-density slope.
            constexpr Real k_densityGradient = k_density * k_gravity / (k_soundSpeed * k_soundSpeed);
            for (int z = 0; z < k_reservoirZ; ++z)
            {
                const Real height = (z + 0.5) * k_spacing;
                const Real density = k_density + k_densityGradient * (k_waterHeight - height);
                for (int y = 0; y < k_reservoirY; ++y)
                {
                    for (int x = 0; x < k_reservoirX; ++x)
                    {
                        const Vec3 position{(x + 0.5) * k_spacing, (y + 0.5) * k_spacing, height};
                        add(FluidParticleInput{position, {}, k_mass, density, {}});
                    }
                }
            }
        }

        /// Records native DEM poses and the SPH reactions held at this DEM endpoint.
        void recordBoxMotion()
        {
            const auto& loads = wallLoads();
            std::array<Vec3, k_boxCount> positions, velocities;
            std::array<Quaternion, k_boxCount> orientations;
#if FUNDEMGAMMA_SPH_HAS_GPU
            if (executionMode() == DEMExecutionMode::Gpu)
            {
                // The three boxes occupy consecutive rows after the tank. Only sample their pose and velocity.
                const auto boxes = levelSetParticles().device<
                    PointMass::PositionField, PointMass::VelocityField, RigidBody::OrientationField>();
                const auto firstRow = boxRows_.front();
                const auto stream = cudaStreamPerThread;
                throwOnCudaError(cudaMemcpyAsync(
                    positions.data(), boxes.fieldData<PointMass::PositionField>() + firstRow,
                    k_boxCount * sizeof(Vec3), cudaMemcpyDeviceToHost, stream));
                throwOnCudaError(cudaMemcpyAsync(
                    velocities.data(), boxes.fieldData<PointMass::VelocityField>() + firstRow,
                    k_boxCount * sizeof(Vec3), cudaMemcpyDeviceToHost, stream));
                throwOnCudaError(cudaMemcpyAsync(
                    orientations.data(), boxes.fieldData<RigidBody::OrientationField>() + firstRow,
                    k_boxCount * sizeof(Quaternion), cudaMemcpyDeviceToHost, stream));
                throwOnCudaError(cudaStreamSynchronize(stream));
            }
            else
#endif
            {
                for (std::size_t index = 0; index < k_boxCount; ++index)
                {
                    const auto& box = levelSetParticles().host(boxRows_[index]);
                    positions[index] = box.position();
                    velocities[index] = box.velocity();
                    orientations[index] = box.orientation();
                }
            }
            for (std::size_t index = 0; index < k_boxCount; ++index)
            {
                const auto owner = boxWallOwners_[index];
                const Vec3 force = owner < loads.size() ? loads[owner].force_ : Vec3::zero();
                motion_.push_back({stepIndex(), time(), index, positions[index], velocities[index],
                                   orientations[index], force});
            }
        }

        std::size_t steps_; ///< Requested number of DEM steps.
        std::optional<int> cpuThreadCount_; ///< Host worker count. An empty value selects GPU 0.
        std::array<std::size_t, k_boxCount> boxRows_{}; ///< Native box rows from bottom to top.
        std::array<std::size_t, k_boxCount> boxWallOwners_{}; ///< Matching SPH wall owner rows.
        std::vector<BoxMotion> motion_; ///< Completed endpoint diagnostics.
    };

    /// Parses a positive decimal command-line setting.
    /// @tparam t_integer Integral type of the requested setting.
    /// @param argument Complete decimal argument.
    template <class t_integer>
    t_integer parsePositiveInteger(std::string_view argument)
    {
        t_integer value{};
        const auto* end = argument.data() + argument.size();
        const auto parsed = std::from_chars(argument.data(), end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end || value <= 0)
        {
            throw std::invalid_argument("Step and CPU thread counts must be positive integers.");
        }
        return value;
    }
} // namespace

/// Runs Configuration II with optional DEM step count and execution mode.
int main(int argc, char* argv[])
{
    if (argc > 3)
    {
        std::cerr << "Usage: sphWaterImpactStackedBoxes [steps] [cpuThreads|gpu]\n";
        return 1;
    }

    try
    {
        const auto steps = argc >= 2 ? parsePositiveInteger<std::size_t>(argv[1]) : k_steps;
        std::optional<int> threads = k_cpuThreads;
        if (argc == 3)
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
        WaterImpactStackedBoxes solver(steps, threads);
        solver.configure();
        solver.run();
        solver.writeBoxMotion();
        const auto& result = solver.result();
        if (result.fluid_.size() != k_fluidCount)
        {
            throw std::runtime_error("The stacked-box example did not retain the initial fluid population.");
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
