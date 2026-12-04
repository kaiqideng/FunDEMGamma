/// @file sphereBounce.cpp
#include "data/AnimationOutput.h"
#include "geometry/types/myLevelsetGeometry.h"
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

    constexpr Real k_radius = 0.005;
    constexpr Real k_density = 2500;
    constexpr Real k_domainSideLength = 0.5;
    constexpr Vec3 k_initialPosition{0.25, 0.25, k_domainSideLength};
    constexpr Vec3 k_gravity{0, 0, -9.81};
    constexpr Real k_collisionTime = 0.005;
    constexpr Real k_timeStep = k_collisionTime / 50;
    constexpr std::size_t k_stepCount = 20000;
    constexpr Real k_sphereMass = (4 * k_pi / 3) * k_radius * k_radius * k_radius * k_density;
    constexpr Real k_collisionAngularFrequency = k_pi / k_collisionTime;
    // MercuryDPM calibrates the stiffness with the effective mass of two identical spheres.
    constexpr Real k_normalStiffness = 0.5 * k_sphereMass * k_collisionAngularFrequency * k_collisionAngularFrequency;

    /// Runs MercuryDPM Tutorial 3 with one State snapshot per completed step.
    class SphereBounce final : public Solver
    {
    public:
        /// Sets the location of the Solver's State and animation output.
        explicit SphereBounce(const std::filesystem::path& outputDirectory)
        {
            setOutputDirectory(outputDirectory.string());
        }

        /// Configures one elastic sphere above the fixed plane at z = 0.
        void configure() override
        {
            setExecutionCpu(1);
            setDomain({}, {k_domainSideLength, k_domainSideLength, k_domainSideLength});
            setGravity(k_gravity);
            setTimeStep(k_timeStep);
            setStateOutputIntervalSteps(1);
            addSteps(k_stepCount);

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
            sphere.setPosition(k_initialPosition);
            add(sphere);

            levelset::PlaneWall plane(Vec3::unitZ(), k_domainSideLength);
            plane.buildLevelsetGrid(Real{0.02});
            const int geometryIndex = static_cast<int>(add(plane));
            LevelSetParticle wall;
            wall.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex, materialIndex);
            wall.setPosition({k_initialPosition.x, k_initialPosition.y, 0});
            add(wall);
        }
    };

    /// Reads a State column with the specified number of scalar components.
    void readStateDataset(void* values, hid_t file, const char* name, hid_t valueType, hssize_t valueCount)
    {
        const outputDetail::Dataset dataset{H5Dopen2(file, name, H5P_DEFAULT)};
        const outputDetail::DataSpace shape{H5Dget_space(dataset.id())};
        if (H5Sget_simple_extent_npoints(shape.id()) != valueCount ||
            H5Dread(dataset.id(), valueType, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) < 0)
        {
            throw std::runtime_error(std::string("Unable to read State dataset ") + name);
        }
    }

    /// Reads a scalar attribute from the State file header.
    void readStateAttribute(void* value, hid_t file, const char* name, hid_t valueType)
    {
        const outputDetail::Attribute attribute{H5Aopen(file, name, H5P_DEFAULT)};
        const outputDetail::DataSpace shape{H5Aget_space(attribute.id())};
        if (H5Sget_simple_extent_npoints(shape.id()) != 1 || H5Aread(attribute.id(), valueType, value) < 0)
        {
            throw std::runtime_error(std::string("Unable to read State attribute ") + name);
        }
    }

    /// Extracts and verifies the energy time series from one completed initialization directory.
    void writeKineticEnergyCsv(
        const std::filesystem::path& initializationDirectory,
        const std::filesystem::path& csvPath)
    {
        const auto modelSpheresPath = initializationDirectory / "model" / "spheres.h5";
        const outputDetail::File modelSpheres{H5Fopen(modelSpheresPath.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        Real inverseMass{0};
        readStateDataset(&inverseMass, modelSpheres.id(), "inverse_mass", H5T_NATIVE_DOUBLE, 1);
        if (!isFinite(inverseMass) || inverseMass <= 0)
        {
            throw std::runtime_error("The State model must contain one sphere with positive inverse mass.");
        }

        std::ostringstream samples;
        samples << "step,time_s,position_z_m,velocity_z_m_per_s,kinetic_energy_J,contact_force_z_N,contact_count\n"
                << std::setprecision(std::numeric_limits<Real>::max_digits10);
        std::size_t firstContactStep{0};
        std::size_t firstSeparationStep{0};
        Real firstReboundHeight{0};
        Real previousHeight{0};
        for (std::size_t step = 0; step <= k_stepCount; ++step)
        {
            std::ostringstream stepDirectoryName;
            stepDirectoryName << "step_" << std::setfill('0') << std::setw(12) << step;
            const auto stepDirectory = initializationDirectory / stepDirectoryName.str();
            const auto spheresPath = stepDirectory / "spheres.h5";
            const outputDetail::File spheres{H5Fopen(spheresPath.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};

            std::uint64_t savedStep{0};
            Real sampleTime{0};
            std::array<Real, 3> position{};
            std::array<Real, 3> velocity{};
            std::array<Real, 3> angularVelocity{};
            std::array<Real, 3> force{};
            readStateAttribute(&savedStep, spheres.id(), "step_index", H5T_NATIVE_UINT64);
            readStateAttribute(&sampleTime, spheres.id(), "time", H5T_NATIVE_DOUBLE);
            readStateDataset(position.data(), spheres.id(), "position", H5T_NATIVE_DOUBLE, 3);
            readStateDataset(velocity.data(), spheres.id(), "velocity", H5T_NATIVE_DOUBLE, 3);
            readStateDataset(angularVelocity.data(), spheres.id(), "angular_velocity", H5T_NATIVE_DOUBLE, 3);
            readStateDataset(force.data(), spheres.id(), "force", H5T_NATIVE_DOUBLE, 3);

            const auto wallRangesPath = stepDirectory / "sphere_level_set_contact_ranges.h5";
            const outputDetail::File wallRanges{H5Fopen(wallRangesPath.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
            int wallContactCount{0};
            readStateDataset(&wallContactCount, wallRanges.id(), "count", H5T_NATIVE_INT, 1);

            const Real height = position[2];
            const Vec3 fullStepVelocity{velocity[0], velocity[1], velocity[2]};
            const Vec3 spin{angularVelocity[0], angularVelocity[1], angularVelocity[2]};
            // The fixed model provided a positive inverse mass. The centered impact produces no spin.
            const Real kineticEnergy = 0.5 * normSquared(fullStepVelocity) / inverseMass;
            const Real expectedContactForce = k_normalStiffness * std::max(Real{0}, k_radius - height);
            if (savedStep != step || !isFinite(sampleTime) || std::abs(sampleTime - step * k_timeStep) > 1.e-12 ||
                !isFinite(height) || !isFinite(kineticEnergy) || !isFinite(force[2]) ||
                !isFinite(spin) || normSquared(spin) > 1.e-20 ||
                wallContactCount != static_cast<int>(height < k_radius) ||
                std::abs(force[2] - expectedContactForce) > 1.e-10)
            {
                throw std::runtime_error("Invalid elastic sphere State at step " + std::to_string(step));
            }

            if (firstContactStep == 0 && wallContactCount != 0)
            {
                firstContactStep = step;
            }
            if (firstContactStep == 0)
            {
                const Real expectedVelocity = k_gravity.z * sampleTime;
                const Real expectedHeight = k_initialPosition.z + 0.5 * expectedVelocity * sampleTime;
                if (std::abs(height - expectedHeight) > 1.e-11 ||
                    std::abs(fullStepVelocity.z - expectedVelocity) > 1.e-11)
                {
                    throw std::runtime_error("The initial descent differs from the free-fall solution.");
                }
            }
            else if (firstSeparationStep == 0 && wallContactCount == 0)
            {
                firstSeparationStep = step;
            }
            if (firstSeparationStep != 0 && firstReboundHeight == 0 && fullStepVelocity.z <= 0)
            {
                firstReboundHeight = previousHeight;
            }

            samples << savedStep << ',' << sampleTime << ',' << height << ',' << fullStepVelocity.z << ','
                    << kineticEnergy << ',' << force[2] << ',' << wallContactCount << '\n';
            previousHeight = height;
        }

        // The prescribed vertical gravity is nonzero.
        const Real expectedFirstContactTime = std::sqrt(2 * (k_initialPosition.z - k_radius) / -k_gravity.z);
        if (firstContactStep == 0 || firstSeparationStep == 0 ||
            std::abs(firstContactStep * k_timeStep - expectedFirstContactTime) > k_timeStep ||
            std::abs(firstReboundHeight - k_initialPosition.z) > 5.e-4)
        {
            throw std::runtime_error("The impact time or first rebound height differs from the reference.");
        }

        std::ofstream csv(csvPath);
        csv << samples.str();
        csv.close();
        if (!csv)
        {
            throw std::runtime_error("Cannot write kinetic energy CSV: " + csvPath.string());
        }
        std::cout << std::setprecision(10)
                  << "State samples: " << k_stepCount + 1 << '\n'
                  << "First contact [s]: " << firstContactStep * k_timeStep << '\n'
                  << "First separation [s]: " << firstSeparationStep * k_timeStep << '\n'
                  << "First rebound apex [m]: " << firstReboundHeight << '\n';
    }
} // namespace

/// Runs the Solver or extracts the time series from a previously written State initialization.
int main(int argc, char** argv)
{
    try
    {
        if (argc == 2)
        {
            SphereBounce solver(argv[1]);
            solver.configure();
            solver.run();
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--extract")
        {
            writeKineticEnergyCsv(argv[2], argv[3]);
            return 0;
        }
        std::cerr << "Usage: sphereBounce OUTPUT_DIRECTORY\n"
                  << "       sphereBounce --extract STATE_INITIALIZATION_DIRECTORY CSV_PATH\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "Sphere bounce: " << error.what() << '\n';
    }
    return 1;
}
