/// @file bondCantilever.cpp
#include "solver/DEMSolver.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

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
    constexpr std::size_t k_tipSampleIntervalSteps = 125;
    constexpr std::size_t k_tipSampleCount = 1 + k_stepCount / k_tipSampleIntervalSteps;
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
    class BondCantilever final : public DEMSolver
    {
    public:
        /// Sets the directory for DEMSolver outputs.
        explicit BondCantilever(const std::filesystem::path& outputDirectory)
        {
            setOutputDirectory(outputDirectory.string());
        }

        /// Configures the beam, clamp and elastic bonds.
        void configure() override
        {
            setExecutionCpu(1);
            setDomain({-k_radius, -k_radius, -k_radius}, {k_beamLength + k_radius, k_radius, k_radius});
            setGravity(Vec3::zero());
            setTimeStep(k_timeStep);
            addSteps(k_stepCount);
            tipSamples_.reserve(k_tipSampleCount);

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

        /// Writes the sampled tip displacement and checks the final static-beam error.
        void writeTipDisplacementCsv() const
        {
            if (tipSamples_.size() != k_tipSampleCount || tipSamples_.back().step_ != k_stepCount)
            {
                throw std::runtime_error("The cantilever did not record the full tip displacement series.");
            }

            const auto directory = std::filesystem::path(outputDirectory()) / "time_series";
            std::filesystem::create_directories(directory);
            const auto csvPath = directory / "tipDisplacement.csv";
            std::ofstream csv(csvPath);
            csv << "step,time_s,tip_displacement_z_m,applied_tip_force_z_N,beam_reference_z_m\n"
                << std::setprecision(std::numeric_limits<Real>::max_digits10);

            const Real initialTipZ = tipSamples_.front().positionZ_;
            Real maximumTipDisplacement = 0;
            for (const auto& sample : tipSamples_)
            {
                const Real tipDisplacement = sample.positionZ_ - initialTipZ;
                const Real tipForce = tipForceAtStep(sample.step_);
                maximumTipDisplacement = std::max(maximumTipDisplacement, tipDisplacement);
                csv << sample.step_ << ',' << sample.time_ << ',' << tipDisplacement << ',' << tipForce << ','
                    << k_tipCompliance * tipForce << '\n';
            }
            csv.close();
            if (!csv)
            {
                throw std::runtime_error("Cannot write tip displacement CSV: " + csvPath.string());
            }

            const Real finalTipDisplacement = tipSamples_.back().positionZ_ - initialTipZ;
            const Real referenceTipDisplacement = k_tipCompliance * k_maximumTipForce;
            std::cout << std::setprecision(10)
                      << "Tip displacement samples: " << tipSamples_.size() << '\n'
                      << "Tip Z at 10 s [mm]: " << 1.e3 * finalTipDisplacement << '\n'
                      << "Maximum sampled tip Z [mm]: " << 1.e3 * maximumTipDisplacement << '\n'
                      << "Euler-Bernoulli reference [mm]: " << 1.e3 * referenceTipDisplacement << '\n';
            if (std::abs(finalTipDisplacement - referenceTipDisplacement) > 0.02 * referenceTipDisplacement)
            {
                throw std::runtime_error("The final tip displacement differs from the static beam reference by over 2%.");
            }
        }

    private:
        /// A scheduled observation of the free-end position.
        struct TipSample
        {
            std::size_t step_; ///< Global DEM step.
            Real time_; ///< DEM time [s].
            Real positionZ_; ///< World Z coordinate of the last sphere [m].
        };

        /// Adds the ramped vertical load and damps each particle's resultant force and torque.
        void applyExternalLoadsCpu(
            const DEMParticleStatesHost<Sphere>& sphereStates,
            const DEMParticleStatesHost<LevelSetParticle>&,
            const SphereRelatedInteractionStorage&,
            const SphereRelatedInteractionStorage&,
            const LevelSetInteractionStorage&,
            std::size_t evaluationStep) override
        {
            if (evaluationStep % k_tipSampleIntervalSteps == 0)
            {
                const auto tipZ = sphereStates[k_tipParticleIndex].position_.z;
                if (sphereStates[0].position_ != Vec3::zero() || !isFinite(tipZ))
                {
                    throw std::runtime_error("Invalid tip position or displaced clamp at step " +
                                             std::to_string(evaluationStep));
                }
                tipSamples_.push_back({evaluationStep, time(), tipZ});
            }
            sphereStates[k_tipParticleIndex].force_.z += tipForceAtStep(evaluationStep);
            for (std::size_t particleIndex = 1; particleIndex < sphereStates.size_; ++particleIndex)
            {
                const auto sphere = sphereStates[particleIndex];
                const Vec3 dampingForce =
                    k_globalDampingCoefficient * norm(sphere.force_) * normalizedOrZero(sphere.velocity_);
                const Vec3 dampingTorque =
                    k_globalDampingCoefficient * norm(sphere.torque_) * normalizedOrZero(sphere.angularVelocity_);
                sphere.force_ -= dampingForce;
                sphere.torque_ -= dampingTorque;
            }
        }

        std::vector<TipSample> tipSamples_; ///< Observations recorded before each sampled second half-kick.
    };
} // namespace

/// Runs the beam and writes the sampled displacement history.
int main(int argc, char** argv)
{
    try
    {
        if (argc == 2)
        {
            BondCantilever solver(argv[1]);
            solver.configure();
            solver.run();
            solver.writeTipDisplacementCsv();
            return 0;
        }
        std::cerr << "Usage: bondCantilever OUTPUT_DIRECTORY\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "Bond cantilever: " << error.what() << '\n';
    }
    return 1;
}
