/// @file capillaryJet.cpp
/// Temporal Rayleigh-Plateau experiment in the translating frame of a free liquid jet.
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

    constexpr Real k_radius = 1.e-3;      ///< Equivalent unperturbed cylinder radius [m].
    constexpr Real k_density = 1000;      ///< Reference density [kg/m^3].
    constexpr Real k_sigma = 0.072;       ///< Surface tension [N/m], also sets units for the off control.
    constexpr Real k_viscosity = 0.005;   ///< Dynamic viscosity [Pa s].
    constexpr Real k_amplitude = 0.20;    ///< Relative radius disturbance before volume normalization.
    constexpr Real k_sampleInterval = 0.01; ///< DEM sampling interval in capillary time units.
    constexpr Real k_holdTime = 0.25;     ///< Require persistent separation over multiple position commits.
    const Real k_tau = std::sqrt(k_density * k_radius * k_radius * k_radius / k_sigma);
    const Real k_speed = k_radius / k_tau;

    class CapillaryJet final : public SPHDEMSolver
    {
    public:
        CapillaryJet(const std::string& name, const fs::path& directory, int resolution, int threads)
            : spacing_(k_radius / resolution), h_(1.3 * spacing_), wavelength_((name == "short" ? 5 : 9) * k_radius),
              sigma_(name == "off" ? 0 : k_sigma)
        {
            fs::create_directories(directory);
            trace_.exceptions(std::ios::failbit | std::ios::badbit);
            trace_.open(directory / "trace.csv");
            trace_ << std::setprecision(16)
                   << "position_time_s,t_over_tau,accepted_time_s,particles,mode,center_radius_over_R,"
                      "gap_over_dx,gap_midpoint_over_R,left_fraction,right_fraction,x_min_over_R,x_max_over_R,"
                      "max_velocity_m_s,max_rel_density_error,mean_velocity_norm_m_s,split\n";
            setExecutionCpu(threads);
            setOutputDirectory((directory / "output").string());
            setAnimationOutputIntervalSteps(25);
        }

        void configure() override
        {
            const Vec3 extent{32 * k_radius, 10 * k_radius, 10 * k_radius};
            setDomain(-extent, extent);
            setGravity({});
            setTimeStep(k_sampleInterval * k_tau);
            setFluidConfig({-extent, extent, {spacing_, h_, k_density, 15 * k_speed, k_viscosity, sigma_}, k_speed});

            // Center a neck at x=0. The squared-radius mean over each period is exactly R^2.
            // Five long or nine short waves occupy the same 45R, so each free end joins a crest.
            const Real halfLength = 22.5 * k_radius;
            const Real radius = k_radius / std::sqrt(1 + 0.5 * k_amplitude * k_amplitude);
            const Real capRadius = (1 + k_amplitude) * radius;
            const int nx = static_cast<int>(std::ceil((halfLength + capRadius) / spacing_));
            const int nr = static_cast<int>(std::ceil(capRadius / spacing_));
            const Real mass = k_density * spacing_ * spacing_ * spacing_;
            for (int i = -nx; i < nx; ++i)
            {
                const Real x = (i + 0.5) * spacing_;
                const Real end = std::abs(x) - halfLength;
                const Real r = radius * (1 - k_amplitude * std::cos(k_twoPi * x / wavelength_));
                const Real r2 = end <= 0 ? r * r : capRadius * capRadius - end * end;
                for (int j = -nr; j < nr; ++j)
                {
                    const Real y = (j + 0.5) * spacing_;
                    for (int k = -nr; k < nr; ++k)
                    {
                        const Real z = (k + 0.5) * spacing_;
                        if (y * y + z * z <= r2)
                        {
                            add(FluidParticleInput{{x, y, z}, {}, mass, k_density, {}});
                            ++count_;
                        }
                    }
                }
            }
            // Inviscid, infinite-cylinder dispersion (MIT 18.357, Lecture 11, Eq. 11.30).
            // Positive means exponential growth, negative means an oscillatory mode.
            const Real q = k_twoPi * k_radius / wavelength_;
            const Real growthSquared =
                (sigma_ / k_sigma) * q * (1 - q * q) * std::cyl_bessel_i(1, q) / std::cyl_bessel_i(0, q);
            std::cout << std::setprecision(12) << "N=" << count_ << " mass_kg=" << count_ * mass << " dx_m=" << spacing_
                      << " h_m=" << h_ << " sigma_N_m=" << sigma_ << " tau_ref_s=" << k_tau
                      << " lambda_R=" << wavelength_ / k_radius << " kR=" << q
                      << " inviscid_growth_squared_tau2=" << growthSquared << std::endl;
        }

        void solve(Real duration)
        {
            addSteps(static_cast<std::size_t>(std::ceil(duration / k_sampleInterval)));
            run();
            trace_.flush();
            std::cout << "last_position_tau=" << lastTime_ << " initial_mode=" << initialMode_
                      << " final_mode=" << mode_ << " max_gap_dx=" << maxGap_
                      << " persistent_center_split=" << (splitTime_ >= 0 ? "yes" : "no");
            if (splitTime_ >= 0)
            {
                std::cout << " split_onset_tau=" << splitTime_;
            }
            std::cout << '\n';
        }

    private:
        void initialize() override
        {
            SPHDEMSolver::initialize();
            sample();
            initialMode_ = mode_;
        }

        void step() override
        {
            SPHDEMSolver::step();
            sample();
        }

        void sample()
        {
            const auto& state = result();
            const Real t = state.positionCommitTime_ / k_tau;
            if (t <= lastTime_)
            {
                return;
            }
            if (state.fluid_.size() != count_)
            {
                throw std::runtime_error("Particle count changed in a closed jet.");
            }
            lastTime_ = t;
            Real moment = 0, weight = 0, centerArea = 0, maxSpeed = 0, densityError = 0;
            Vec3 velocitySum;
            std::vector<Real> x;
            x.reserve(count_);
            for (const auto& row : state.fluid_)
            {
                if (!isFinite(row.position_) || !isFinite(row.velocity_) || !isFinite(row.pressure_) ||
                    !isFinite(row.density_) || row.density_ <= 0)
                {
                    throw std::runtime_error("Invalid fluid state in jet.");
                }
                x.push_back(row.position_.x);
                velocitySum += row.velocity_;
                maxSpeed = std::max(maxSpeed, norm(row.velocity_));
                densityError = std::max(densityError, std::abs(row.density_ / k_density - 1));

                // Hann-weight the central two wavelengths. A neck at the origin has positive mode.
                // Equal particle masses make the small-amplitude moment approximately delta R / R.
                const Real distance = std::abs(row.position_.x);
                if (distance < wavelength_)
                {
                    const Real phase = k_pi * distance / wavelength_;
                    const Real w = 1 + std::cos(phase);
                    moment -= w * std::cos(2 * phase);
                    weight += w;
                }
                // Reference volume times a 1-D triangular kernel, normalized to unit integral.
                const Real width = 2 * spacing_;
                if (distance < width)
                {
                    centerArea += spacing_ * spacing_ * spacing_ * (1 - distance / width) / width;
                }
            }
            if (!(weight > 0))
            {
                throw std::runtime_error("Central mode window is empty.");
            }
            mode_ = moment / weight;
            const Real centerRadius = std::sqrt(centerArea / k_pi);
            std::sort(x.begin(), x.end());
            // An empty axial slab wider than 2h rules out interaction across that slab in 3-D.
            // Search only the seeded central neck and require substantial fluid on both sides.
            Real gap = 0, midpoint = 0, left = 0;
            for (std::size_t i = 1; i < count_; ++i)
            {
                const Real mid = 0.5 * (x[i - 1] + x[i]);
                if (std::abs(mid) < 0.25 * wavelength_ && x[i] - x[i - 1] > gap)
                {
                    gap = x[i] - x[i - 1];
                    midpoint = mid;
                    left = static_cast<Real>(i) / count_;
                }
            }
            const bool split = gap > 2 * h_ && left >= 0.4 && left <= 0.6;
            if (!split)
            {
                onset_ = -1;
            }
            else if (onset_ < 0)
            {
                onset_ = t;
            }
            else if (t - onset_ >= k_holdTime && splitTime_ < 0)
            {
                splitTime_ = onset_;
            }
            maxGap_ = std::max(maxGap_, gap / spacing_);
            trace_ << state.positionCommitTime_ << ',' << t << ',' << state.acceptedTime_ << ',' << count_ << ','
                   << mode_ << ',' << centerRadius / k_radius << ',' << gap / spacing_ << ',' << midpoint / k_radius
                   << ',' << left << ',' << 1 - left << ',' << x.front() / k_radius << ',' << x.back() / k_radius
                   << ',' << maxSpeed << ',' << densityError << ',' << norm(velocitySum) / count_ << ',' << split
                   << '\n';
        }

        Real spacing_, h_, wavelength_, sigma_;
        std::size_t count_{};
        std::ofstream trace_;
        Real initialMode_{}, mode_{}, maxGap_{};
        Real lastTime_{-1}, onset_{-1}, splitTime_{-1};
    };
} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc < 3 || argc > 6)
        {
            throw std::invalid_argument(
                "Usage: capillaryJet long|short|off OUTPUT_DIR [R_PER_DX=4] [END_TAU=10] [THREADS=4]");
        }
        const std::string name = argv[1];
        const int resolution = argc > 3 ? std::stoi(argv[3]) : 4;
        const double duration = argc > 4 ? std::stod(argv[4]) : 10;
        const int threads = argc > 5 ? std::stoi(argv[5]) : 4;
        if ((name != "long" && name != "short" && name != "off") || resolution < 3 || resolution > 100 ||
            !(duration > 0 && duration <= 1000) || threads < 1)
        {
            throw std::invalid_argument("Invalid jet case, resolution, duration or thread count.");
        }
        CapillaryJet jet(name, fs::absolute(argv[2]), resolution, threads);
        jet.configure();
        jet.solve(duration);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
