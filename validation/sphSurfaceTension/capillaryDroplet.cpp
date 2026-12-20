/// @file capillaryDroplet.cpp
/// Three-dimensional Young-Laplace pressure and Rayleigh quadrupole oscillation through SPHDEMSolver.
#include "math/Constants.h"
#include "sph/solver/SPHDEMSolver.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    using namespace fundem;
    namespace fs = std::filesystem;
    constexpr Real k_radius = 1.e-3;
    constexpr Real k_density = 1000;
    constexpr Real k_sigma = 0.072;
    constexpr Real k_speedOfSound = 4;
    constexpr Real k_viscosity = 0.001;
    constexpr Real k_volume = (4.0 / 3) * k_pi * k_radius * k_radius * k_radius;
    const Real k_speed = std::sqrt(k_sigma / (k_density * k_radius));
    const Real k_period = k_twoPi * std::sqrt(k_density * k_radius * k_radius * k_radius / (8 * k_sigma));

    /// Start from the same voxel sphere with or without a volume-preserving axial stretch.
    class Droplet final : public SPHDEMSolver
    {
    public:
        Droplet(const fs::path& directory, int resolution, int threads, bool oscillating)
            : resolution_(resolution), stretch_(oscillating ? 1.06 : 1)
        {
            fs::create_directories(directory);
            trace_.exceptions(std::ios::failbit | std::ios::badbit);
            trace_.open(directory / "trace.csv");
            trace_ << std::setprecision(16)
                   << "time_s,position_time_s,core_pressure_Pa,rms_speed_m_s,max_speed_m_s,centroid_m,quadrupole\n";
            setExecutionCpu(threads);
            setOutputDirectory((directory / "output").string());
            setAnimationOutputIntervalSteps(50);
        }

        /// Match the mass to the requested sphere by rescaling the lattice pitch once before insertion.
        void configure() override
        {
            std::vector<Vec3> centers;
            for (int i = -resolution_; i < resolution_; ++i)
            {
                for (int j = -resolution_; j < resolution_; ++j)
                {
                    for (int k = -resolution_; k < resolution_; ++k)
                    {
                        Vec3 point{i + 0.5, j + 0.5, k + 0.5};
                        if (dot(point, point) <= resolution_ * resolution_)
                        {
                            centers.push_back(point);
                        }
                    }
                }
            }
            count_ = centers.size();
            // At least eight particles for every permitted resolution.
            const Real volume = k_volume / count_;
            const Real spacing = std::cbrt(volume);
            const Real extent = 3 * k_radius;
            const Vec3 maximum{extent, extent, extent};
            setDomain(-maximum, maximum);
            setGravity({});
            setTimeStep(k_period / 400);
            setFluidConfig({-maximum, maximum,
                            {spacing, 1.3 * spacing, k_density, k_speedOfSound, k_viscosity, k_sigma}, k_speed});
            const Real radialScale = 1 / std::sqrt(stretch_);
            for (const auto& point : centers)
            {
                const Vec3 position{radialScale * point.x, radialScale * point.y, stretch_ * point.z};
                add(FluidParticleInput{spacing * position, {}, volume * k_density, k_density, {}});
            }
            std::cout << std::setprecision(12) << "N=" << count_ << " dx=" << spacing
                      << " DeltaP_Pa=" << 2 * k_sigma / k_radius << " T_s=" << k_period << '\n';
        }

        /// Record three inviscid periods, including the pressure transient at startup.
        void solve()
        {
            addSteps(1200);
            run();
        }

    private:
        void step() override
        {
            SPHDEMSolver::step();
            const auto& state = result();
            Vec3 center{};
            Real corePressure = 0, speedSquared = 0, peakSpeed = 0;
            std::size_t coreCount = 0;
            for (const auto& particle : state.fluid_)
            {
                center += particle.position_;
                speedSquared += dot(particle.velocity_, particle.velocity_);
                peakSpeed = std::max(peakSpeed, norm(particle.velocity_));
            }
            if (state.fluid_.size() != count_ || !isFinite(speedSquared))
            {
                throw std::runtime_error("Invalid droplet particle count or velocity.");
            }
            center = center / count_;
            Real axial = 0, radial = 0;
            for (const auto& particle : state.fluid_)
            {
                const Vec3 point = particle.position_ - center;
                if (norm(point) < 0.5 * k_radius)
                {
                    corePressure += particle.pressure_;
                    ++coreCount;
                }
                axial += point.z * point.z;
                radial += point.x * point.x + point.y * point.y;
            }
            if (coreCount == 0 || !(axial + radial > 0) || !isFinite(corePressure))
            {
                throw std::runtime_error("Empty or non-finite droplet sample.");
            }
            trace_ << state.acceptedTime_ << ',' << state.positionCommitTime_ << ',' << corePressure / coreCount << ','
                   << std::sqrt(speedSquared / count_) << ',' << peakSpeed << ',' << norm(center) << ','
                   << (2 * axial - radial) / (axial + radial) << '\n';
        }

        int resolution_;
        Real stretch_;
        std::size_t count_{};
        std::ofstream trace_;
    };
} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc < 3 || argc > 5)
        {
            throw std::invalid_argument("Usage: capillaryDroplet static|oscillating OUTPUT_DIR [R_PER_DX=10] [THREADS=4]");
        }
        const std::string name = argv[1];
        const int resolution = argc > 3 ? std::stoi(argv[3]) : 10;
        const int threads = argc > 4 ? std::stoi(argv[4]) : 4;
        if ((name != "static" && name != "oscillating") || resolution < 4 || resolution > 100 || threads < 1)
        {
            throw std::invalid_argument("Invalid droplet case, resolution or thread count.");
        }
        Droplet droplet(fs::absolute(argv[2]), resolution, threads, name == "oscillating");
        droplet.configure();
        droplet.solve();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
