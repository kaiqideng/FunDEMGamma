/// @file bondCantilever.cpp
#include "data/AnimationOutput.h"
#include "solver/Solver.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace
{
    using namespace fundem;

    constexpr int k_particleCount = 11;
    constexpr int k_tipParticleIndex = k_particleCount - 1;
    constexpr Real k_particleDiameter = 0.4;
    constexpr Real k_radius = 0.5 * k_particleDiameter;
    constexpr Real k_beamLength = k_tipParticleIndex * k_particleDiameter;
    constexpr Real k_density = 7800;
    constexpr Real k_youngModulus = 200.e9;
    constexpr Real k_poissonRatio = 0.3;
    constexpr Real k_maximumTipForce = 100.e3;
    constexpr Real k_loadRampDuration = 1;
    constexpr Real k_globalDampingCoefficient = 0.1;
    constexpr Real k_timeStep = 4.e-5;
    constexpr std::size_t k_stepCount = 250000;
    constexpr std::size_t k_stateIntervalSteps = 125;
    constexpr Real k_sectionArea = k_pi * k_radius * k_radius;
    constexpr Real k_secondMomentOfArea = 0.25 * k_sectionArea * k_radius * k_radius;
    // The circular section and Young's modulus are both positive.
    constexpr Real k_tipCompliance = k_beamLength * k_beamLength * k_beamLength /
                                      (3 * k_youngModulus * k_secondMomentOfArea);

    /// Returns the prescribed upward tip force [N] at the specified step.
    Real tipForceAtStep(std::size_t step) noexcept
    {
        // The prescribed load ramp has a positive duration.
        return k_maximumTipForce * std::min(step * k_timeStep / k_loadRampDuration, Real{1});
    }

    /// Runs the inherited eleven-sphere cantilever with fixed-end rotation and translation.
    class BondCantilever final : public Solver
    {
    public:
        /// Sets the directory for Solver outputs.
        explicit BondCantilever(const std::filesystem::path& outputDirectory)
        {
            setOutputDirectory(outputDirectory.string());
        }

        /// Configures the beam, clamp, elastic bonds, and State cadence.
        void configure() override
        {
            setExecutionCpu(1);
            setDomain({-k_radius, -k_radius, -k_radius}, {k_beamLength + k_radius, k_radius, k_radius});
            setGravity(Vec3::zero());
            setTimeStep(k_timeStep);
            setStateOutputIntervalSteps(k_stateIntervalSteps);
            addSteps(k_stepCount);

            ParticleMaterial particleMaterial;
            particleMaterial.setDensity(k_density);
            particleMaterial.setYoungModulus(k_youngModulus);
            particleMaterial.setPoissonRatio(k_poissonRatio);
            const int particleMaterialIndex = static_cast<int>(add(particleMaterial));

            LinearContactMaterial contactMaterial;
            contactMaterial.setParticleMaterialIndices(
                particleMaterials(), particleMaterialIndex, particleMaterialIndex);
            contactMaterial.setStiffnessEnabled(true);
            contactMaterial.setNormalStiffness(0);
            contactMaterial.setSlidingStiffness(0);
            add(contactMaterial);

            BondMaterial bondMaterial;
            bondMaterial.setYoungModulus(k_youngModulus);
            bondMaterial.setPoissonRatio(k_poissonRatio);
            const int bondMaterialIndex = static_cast<int>(add(bondMaterial));

            for (int particleIndex = 0; particleIndex < k_particleCount; ++particleIndex)
            {
                Sphere sphere;
                sphere.setRadiusAndParticleMaterialIndex(particleMaterials(), k_radius, particleMaterialIndex);
                sphere.setPosition({particleIndex * k_particleDiameter, 0, 0});
                if (particleIndex == 0)
                {
                    sphere.setInfiniteMass();
                }
                add(sphere);
            }

            for (int masterParticleIndex = 0; masterParticleIndex < k_tipParticleIndex; ++masterParticleIndex)
            {
                const int slaveParticleIndex = masterParticleIndex + 1;
                const Vec3 bondMidpoint{(masterParticleIndex + 0.5) * k_particleDiameter, 0, 0};
                Bond bond;
                bond.setBondMaterialIndexAndCrossSectionArea(bondMaterial, bondMaterialIndex, k_sectionArea);
                bond.setBeamStiffness(bondMaterials(), k_radius, k_particleDiameter);
                bond.setParticlePair(spheres(), bondMidpoint, -Vec3::unitX(), masterParticleIndex, slaveParticleIndex);
                add(bond);
            }
        }

    private:
        /// Adds the ramped vertical load and damps each particle's resultant force and torque.
        void applyExternalLoadsCpu(
            const HostParticleStates<Sphere>& sphereStates,
            const HostParticleStates<LevelSetParticle>&,
            const SphereRelatedInteractionStorage&,
            const SphereRelatedInteractionStorage&,
            const LevelSetInteractionStorage&,
            std::size_t evaluationStep) override
        {
            sphereStates[k_tipParticleIndex].force.z += tipForceAtStep(evaluationStep);
            for (std::size_t particleIndex = 1; particleIndex < sphereStates.size; ++particleIndex)
            {
                const auto sphere = sphereStates[particleIndex];
                const Vec3 dampingForce =
                    k_globalDampingCoefficient * norm(sphere.force) * normalizedOrZero(sphere.velocity);
                const Vec3 dampingTorque =
                    k_globalDampingCoefficient * norm(sphere.torque) * normalizedOrZero(sphere.angularVelocity);
                sphere.force -= dampingForce;
                sphere.torque -= dampingTorque;
            }
        }
    };

    /// Reads a single numeric attribute from a State file header.
    void readStateAttribute(void* value, hid_t file, const char* name, hid_t valueType)
    {
        const outputDetail::Attribute attribute{H5Aopen(file, name, H5P_DEFAULT)};
        const outputDetail::DataSpace shape{H5Aget_space(attribute.id())};
        if (H5Sget_simple_extent_npoints(shape.id()) != 1 || H5Aread(attribute.id(), valueType, value) < 0)
        {
            throw std::runtime_error(std::string("Unable to read State attribute ") + name);
        }
    }

    /// Extracts the free-end Z displacement and the static beam reference at every saved step.
    void writeTipDisplacementCsv(const std::filesystem::path& initializationDirectory,
                                 const std::filesystem::path& csvPath)
    {
        std::ofstream csv(csvPath);
        csv << "step,time_s,tip_displacement_z_m,applied_tip_force_z_N,beam_reference_z_m\n"
            << std::setprecision(std::numeric_limits<Real>::max_digits10);

        Real initialTipZ{0};
        Real tipDisplacement{0};
        Real maximumTipDisplacement{0};
        for (std::size_t step = 0; step <= k_stepCount; step += k_stateIntervalSteps)
        {
            std::ostringstream stepDirectoryName;
            stepDirectoryName << "step_" << std::setfill('0') << std::setw(12) << step;
            const auto spheresPath = initializationDirectory / stepDirectoryName.str() / "spheres.h5";
            const outputDetail::File spheres{H5Fopen(spheresPath.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
            const outputDetail::Dataset positionsDataset{H5Dopen2(spheres.id(), "position", H5P_DEFAULT)};
            const outputDetail::DataSpace shape{H5Dget_space(positionsDataset.id())};
            std::array<Real, 3 * k_particleCount> positions{};
            if (H5Sget_simple_extent_npoints(shape.id()) != positions.size() ||
                H5Dread(positionsDataset.id(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, positions.data()) < 0)
            {
                throw std::runtime_error("Cannot read the cantilever sphere positions.");
            }

            std::uint64_t savedStep{0};
            Real savedTime{0};
            readStateAttribute(&savedStep, spheres.id(), "step_index", H5T_NATIVE_UINT64);
            readStateAttribute(&savedTime, spheres.id(), "time", H5T_NATIVE_DOUBLE);
            const Real tipZ = positions[3 * k_tipParticleIndex + 2];
            if (savedStep != step || !isFinite(savedTime) || std::abs(savedTime - step * k_timeStep) > 1.e-9 ||
                positions[0] != 0 || positions[1] != 0 || positions[2] != 0 || !isFinite(tipZ))
            {
                throw std::runtime_error("Invalid State or displaced clamp at step " + std::to_string(step));
            }

            if (step == 0)
            {
                initialTipZ = tipZ;
            }
            tipDisplacement = tipZ - initialTipZ;
            maximumTipDisplacement = std::max(maximumTipDisplacement, tipDisplacement);
            const Real tipForce = tipForceAtStep(step);
            csv << savedStep << ',' << savedTime << ',' << tipDisplacement << ',' << tipForce << ','
                << k_tipCompliance * tipForce << '\n';
        }
        csv.close();
        if (!csv)
        {
            throw std::runtime_error("Cannot write tip displacement CSV: " + csvPath.string());
        }

        const Real referenceTipDisplacement = k_tipCompliance * k_maximumTipForce;
        std::cout << std::setprecision(10)
                  << "State samples: " << 1 + k_stepCount / k_stateIntervalSteps << '\n'
                  << "Tip Z at 10 s [mm]: " << 1.e3 * tipDisplacement << '\n'
                  << "Maximum sampled tip Z [mm]: " << 1.e3 * maximumTipDisplacement << '\n'
                  << "Euler-Bernoulli reference [mm]: " << 1.e3 * referenceTipDisplacement << '\n';
        if (std::abs(tipDisplacement - referenceTipDisplacement) > 0.02 * referenceTipDisplacement)
        {
            throw std::runtime_error("The final tip displacement differs from the static beam reference by over 2%.");
        }
    }
} // namespace

/// Runs the beam or extracts the displacement curve from a saved State initialization.
int main(int argc, char** argv)
{
    try
    {
        if (argc == 2)
        {
            BondCantilever solver(argv[1]);
            solver.configure();
            solver.run();
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--extract")
        {
            writeTipDisplacementCsv(argv[2], argv[3]);
            return 0;
        }
        std::cerr << "Usage: bondCantilever OUTPUT_DIRECTORY\n"
                  << "       bondCantilever --extract STATE_INITIALIZATION_DIRECTORY CSV_PATH\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "Bond cantilever: " << error.what() << '\n';
    }
    return 1;
}
