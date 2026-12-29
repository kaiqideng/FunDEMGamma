/// @file sphJet.cpp
/// Fixed-nozzle validation through the public coupled solver and its native restart files.
#include "geometry/types/myLevelsetGeometry.h"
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
#include <string_view>
#include <vector>

namespace
{
    namespace fs = std::filesystem;
    using namespace fundem;

    constexpr Real k_spacing = 0.01;
    constexpr Real k_density = 1000;
    constexpr Real k_radius = 0.026;
    constexpr Real k_speed = 1;
    constexpr Real k_gravity = 9.81;
    constexpr Real k_timeStep = 0.00025;
    constexpr Real k_plateCenterX = 0.075;
    constexpr std::size_t k_flightSteps = 560;
    constexpr std::size_t k_splitStep = 173;
    constexpr std::size_t k_layerSize = 21; ///< Integer lattice points within a radius of 2.6 spacings.
    constexpr std::size_t k_flightLayers = 12;
    constexpr std::string_view k_cases[] = {"horizontal", "gravity", "fixed", "free", "restart", "multiple"};

    /// Reject a violated conservation or identity check while preserving measured deviations for inspection.
    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    /// One single-threaded solver records accepted states without changing the native load or output callbacks.
    class JetCase final : public SPHDEMSolver
    {
    public:
        /// Keep the numerical traces outside the solver-managed animation and checkpoint directory.
        JetCase(std::string_view name, const fs::path& directory, Real spacing = k_spacing)
            : name_(name), directory_(directory), spacing_(spacing)
        {
            fs::create_directories(directory_);
            trace_.exceptions(std::ios::failbit | std::ios::badbit);
            trace_.open(directory_ / "trace.csv");
            trace_ << std::setprecision(17)
                   << "dem_time_s,accepted_time_s,position_time_s,count,free_0,inlet_0,free_1,inlet_1,"
                      "force_x_N,plate_displacement_m,plate_speed_m_s\n";
            setExecutionCpu(1);
            setOutputDirectory((directory_ / "output").string());
            setAnimationOutputIntervalSteps(80);
        }

        /// Use one horizontal jet, optionally adding gravity, a target, or an independent delayed outlet.
        void configure() override
        {
            const Vec3 minimum{-0.25, -0.4, -0.4};
            const Vec3 maximum{0.45, 0.4, 0.4};
            setDomain(minimum, maximum);
            setTimeStep(k_timeStep);
            setGravity(name_ == "gravity" || name_ == "restart" ? Vec3{0, 0, -k_gravity} : Vec3{});
            setFluidConfig({minimum, maximum, {spacing_, 1.3 * spacing_, k_density, 20, 0.001}, k_speed});

            if (hasPlate())
            {
                const bool fixed = name_ == "fixed";
                ParticleMaterial material;
                material.setDensity(1000);
                material.setYoungModulus(2.e6);
                material.setPoissonRatio(0.25);
                const int materialIndex = static_cast<int>(add(material));
                levelset::BoxWall box({0.03, 0.20, 0.20});
                box.buildLevelsetGrid(0.005, 4, fixed);
                LevelSetParticle plate;
                plate.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), add(box), materialIndex);
                plate.setPosition({k_plateCenterX, 0, 0});
                setWallSampling({}, spacing_);
                bindLevelSetWall(add(plate));
            }

            FluidJet jet;
            jet.direction_ = {1, 0, 0};
            jet.radius_ = k_radius;
            jet.speed_ = k_speed;
            jet.duration_ = hasPlate() ? 0.26 : 0.12;
            if (name_ == "multiple")
            {
                jet.outletCenter_ = {0, 0.08, 0};
                jet.startTime_ = 0.01;
                jet.duration_ = 0.08;
            }
            require(add(jet) == 0, "The first jet must have index zero.");
            if (name_ == "multiple")
            {
                jet.outletCenter_ = {0, -0.08, 0.06};
                jet.direction_ = {0, 0, -1};
                jet.radius_ = 0.016;
                jet.speed_ = 0.5;
                jet.startTime_ = 0.04;
                jet.duration_ = 0.12;
                require(add(jet) == 1, "The second jet must have index one.");
            }
        }

        /// Schedule the requested number of complete DEM steps, including normal frame and restart output.
        void advance(std::size_t steps)
        {
            addSteps(steps);
            run();
            trace_.flush();
        }

        /// Validate the emitted mass and report trajectory, momentum transfer or source separation.
        void evaluate() const
        {
            const auto& fluid = result().fluid_;
            require(std::none_of(fluid.begin(), fluid.end(), [](const FluidState& row) { return row.isJetInlet_; }),
                    "An inlet retained particles after shutdown.");
            const Real particleMass = k_density * spacing_ * spacing_ * spacing_;
            std::cout << name_ << " spacing_m=" << spacing_ << " particles=" << fluid.size()
                      << " mass_kg=" << particleMass * fluid.size();
            if (name_ == "multiple")
            {
                // Eight 21-particle layers and six 9-particle layers, with distinct axes and speeds.
                constexpr std::size_t k_firstCount = 8 * k_layerSize;
                constexpr std::size_t k_secondCount = 6 * 9;
                const auto firstCount = std::count(owners_.begin(), owners_.end(), 0);
                require(firstCount == k_firstCount && fluid.size() == k_firstCount + k_secondCount,
                        "Unexpected final populations for the two outlets.");
                require(sawEmpty_ && sawFirst_ && sawBoth_ && sawSecond_, "A jet did not start or stop independently.");
                std::cout << " jet0=" << firstCount << " jet1=" << fluid.size() - firstCount
                          << " stable_ids=yes independent_schedule=yes\n";
            }
            else if (hasPlate())
            {
                // Independent lattice counts for the three plate resolutions (4, 5 and 10 mm).
                const std::size_t sectionCount = spacing_ == 0.004 ? 137 : spacing_ == 0.005 ? 89 : 21;
                const std::size_t layers = spacing_ == 0.004 ? 65 : spacing_ == 0.005 ? 52 : 26;
                require(fluid.size() == layers * sectionCount, "The plate case received the wrong fluid mass.");
                evaluatePlate(sectionCount);
            }
            else
            {
                require(fluid.size() == k_flightLayers * k_layerSize, "The flight case received the wrong fluid mass.");
                evaluateFlight();
            }
        }

    private:
        /// Select the two cases with a level-set plate.
        bool hasPlate() const noexcept
        {
            return name_ == "fixed" || name_ == "free";
        }

        /// Track original IDs through sorting, check source activation, and integrate the DEM reaction.
        void step() override
        {
            SPHDEMSolver::step();
            const auto& state = result();
            require(state.fluid_.size() >= owners_.size(), "An emitted particle disappeared.");
            std::size_t released[2]{};
            std::size_t inlet[2]{};
            for (std::size_t id = 0; id < state.fluid_.size(); ++id)
            {
                const auto& row = state.fluid_[id];
                require(row.originalId_ == id && (row.jetIndex_ == 0 || (name_ == "multiple" && row.jetIndex_ == 1)),
                        "Invalid particle ID or source.");
                require(isFinite(row.position_) && isFinite(row.velocity_) && isFinite(row.density_) &&
                            row.density_ > 0 && isFinite(row.pressure_),
                        "Invalid particle state.");
                if (id == owners_.size())
                {
                    owners_.push_back(row.jetIndex_);
                }
                require(owners_[id] == row.jetIndex_, "An existing particle changed sources.");
                ++(row.isJetInlet_ ? inlet[row.jetIndex_] : released[row.jetIndex_]);
            }
            if (name_ == "multiple")
            {
                if (stepIndex() == 20)
                {
                    sawEmpty_ = state.fluid_.empty();
                }
                if (stepIndex() == 100)
                {
                    sawFirst_ = released[0] && inlet[0] && !released[1] && !inlet[1];
                }
                if (stepIndex() == 260)
                {
                    sawBoth_ = inlet[0] && inlet[1] && released[0] && released[1];
                }
                if (stepIndex() == 440)
                {
                    sawSecond_ = !inlet[0] && released[0] == 8 * k_layerSize && inlet[1] && released[1];
                }
            }

            Real force = 0;
            Real displacement = 0;
            Real speed = 0;
            if (hasPlate())
            {
                const auto& plate = levelSetParticles().host(0);
                force = plate.force().x;
                displacement = plate.position().x - k_plateCenterX;
                speed = plate.velocity().x;
                const Real impulse = 0.5 * k_timeStep * (previousForce_ + force);
                totalImpulse_ += impulse;
                // Average over [0.14, 0.24] s after the leading layer arrives at about 0.06 s.
                if (stepIndex() > 560 && stepIndex() <= 960)
                {
                    sampledImpulse_ += impulse;
                }
                previousForce_ = force;
            }
            trace_ << time() << ',' << state.acceptedTime_ << ',' << state.positionCommitTime_ << ','
                   << state.fluid_.size() << ',' << released[0] << ',' << inlet[0] << ',' << released[1]
                   << ',' << inlet[1] << ',' << force << ',' << displacement << ',' << speed << '\n';
        }

        /// Compare centroid positions at the committed advection time against free-flight kinematics.
        void evaluateFlight() const
        {
            const auto& state = result();
            std::ofstream flight(directory_ / "flight.csv");
            flight.exceptions(std::ios::failbit | std::ios::badbit);
            flight << std::setprecision(17)
                   << "layer,age_s,x_m,z_m,ballistic_x_m,ballistic_z_m,vx_m_s,spacing_m\n";
            Real previousX = 0;
            Real maxSpacingError = 0;
            Real maxSpeedError = 0;
            Real maxDropError = 0;
            Real squaredDropError = 0;
            for (std::size_t layer = 0; layer < k_flightLayers; ++layer)
            {
                Vec3 center;
                Vec3 meanVelocity;
                for (std::size_t slot = 0; slot < k_layerSize; ++slot)
                {
                    const auto& row = state.fluid_[layer * k_layerSize + slot];
                    center += row.position_;
                    meanVelocity += row.velocity_;
                }
                // Layer size and outlet speed are strictly positive fixture constants.
                center = center / static_cast<Real>(k_layerSize);
                meanVelocity = meanVelocity / static_cast<Real>(k_layerSize);
                const Real age = state.positionCommitTime_ - (layer + 0.5) * k_spacing / k_speed;
                const Real expectedZ = name_ == "gravity" ? -0.5 * k_gravity * age * age : 0;
                const Real spacing = previousX - center.x;
                if (layer > 0)
                {
                    maxSpacingError = std::max(maxSpacingError, std::abs(spacing - k_spacing));
                }
                previousX = center.x;
                maxSpeedError = std::max(maxSpeedError, std::abs(meanVelocity.x - k_speed));
                maxDropError = std::max(maxDropError, std::abs(center.z - expectedZ));
                squaredDropError += (center.z - expectedZ) * (center.z - expectedZ);
                flight << layer << ',' << age << ',' << center.x << ',' << center.z << ',' << k_speed * age << ','
                       << expectedZ << ',' << meanVelocity.x << ',';
                if (layer > 0)
                {
                    flight << spacing;
                }
                flight << '\n';
            }
            std::cout << " max_layer_spacing_error_m=" << maxSpacingError << " max_axial_speed_error_m_s=" << maxSpeedError
                      << " max_drop_error_m=" << maxDropError
                      << " rms_drop_error_m=" << std::sqrt(squaredDropError / k_flightLayers) << '\n';
        }

        /// Compare the fixed-plate reaction with both continuum and lattice momentum flux.
        /// For a moving plate, compare integrated force with the actual change in momentum.
        void evaluatePlate(std::size_t sectionCount) const
        {
            const auto& plate = levelSetParticles().host(0);
            const Real meanForce = sampledImpulse_ / 0.10;
            require(meanForce > 0 && totalImpulse_ > 0, "The jet did not push the plate along the injection axis.");
            std::cout << " mean_force_N=" << meanForce << " impulse_Ns=" << totalImpulse_;
            if (name_ == "fixed")
            {
                constexpr Real k_flux = k_density * k_speed * k_speed;
                constexpr Real k_circularForce = k_flux * k_pi * k_radius * k_radius;
                const Real discreteForce = k_flux * sectionCount * spacing_ * spacing_;
                require(plate.position().x == k_plateCenterX && plate.velocity().x == 0, "The fixed plate moved.");
                std::cout << " circular_force_N=" << k_circularForce << " lattice_force_N=" << discreteForce
                          << " circular_error_pct=" << 100 * (meanForce - k_circularForce) / k_circularForce
                          << " lattice_error_pct=" << 100 * (meanForce - discreteForce) / discreteForce << '\n';
            }
            else
            {
                require(plate.inverseMass() > 0 && plate.position().x > k_plateCenterX && plate.velocity().x > 0,
                        "The free plate did not respond to the jet.");
                const Real momentum = plate.velocity().x / plate.inverseMass();
                std::cout << " displacement_m=" << plate.position().x - k_plateCenterX
                          << " speed_m_s=" << plate.velocity().x << " momentum_Ns=" << momentum
                          << " impulse_error_Ns=" << std::abs(totalImpulse_ - momentum) << '\n';
                require(std::abs(totalImpulse_ - momentum) < 1.e-10, "The plate impulse does not match its momentum.");
            }
        }

        std::string_view name_;
        fs::path directory_;
        Real spacing_;
        std::ofstream trace_;
        std::vector<int> owners_;
        Real previousForce_{};
        Real totalImpulse_{};
        Real sampledImpulse_{};
        bool sawEmpty_{};
        bool sawFirst_{};
        bool sawBoth_{};
        bool sawSecond_{};
    };

    /// Split the falling jet while some particles are free and additional layers remain to be emitted.
    void compareRestart(const fs::path& directory)
    {
        JetCase continuous("restart", directory / "continuous");
        continuous.configure();
        continuous.advance(k_flightSteps);
        JetCase first("restart", directory / "first");
        first.configure();
        first.advance(k_splitStep);
        const auto& split = first.result().fluid_;
        require(split.size() < k_layerSize * k_flightLayers &&
                    std::any_of(split.begin(), split.end(), [](const FluidState& row) { return row.isJetInlet_; }) &&
                    std::any_of(split.begin(), split.end(), [](const FluidState& row) { return !row.isJetInlet_; }),
                "The restart point must exercise both free particles and active injection.");
        JetCase resumed("restart", directory / "resumed");
        resumed.loadFastStart(directory / "first" / "output" / "checkpoint" / "restart.fstart");
        resumed.advance(k_flightSteps - k_splitStep);
        const auto& original = continuous.result().fluid_;
        const auto& restored = resumed.result().fluid_;
        require(original.size() == k_layerSize * k_flightLayers && original.size() == restored.size(),
                "The restarted jet changed the emitted mass.");
        Real positionError = 0;
        Real velocityError = 0;
        Real densityError = 0;
        Real pressureError = 0;
        for (std::size_t id = 0; id < original.size(); ++id)
        {
            const auto& a = original[id];
            const auto& b = restored[id];
            require(a.originalId_ == b.originalId_ && a.jetIndex_ == b.jetIndex_ && !a.isJetInlet_ && !b.isJetInlet_,
                    "Reloading changed particle identity or the final release state.");
            positionError = std::max(positionError, norm(a.position_ - b.position_));
            velocityError = std::max(velocityError, norm(a.velocity_ - b.velocity_));
            densityError = std::max(densityError, std::abs(a.density_ - b.density_));
            pressureError = std::max(pressureError, std::abs(a.pressure_ - b.pressure_));
        }
        std::cout << "restart split_count=" << split.size() << " final_count=" << restored.size()
                  << " max_position_error_m=" << positionError << " max_velocity_error_m_s=" << velocityError
                  << " max_density_error_kg_m3=" << densityError << " max_pressure_error_Pa=" << pressureError << '\n';
        require(positionError < 1.e-9 && velocityError < 1.e-8 && densityError < 1.e-6 && pressureError < 1.e-3,
                "The restarted jet diverged from the continuous run.");
    }
} // namespace

/// Run one case or the entire suite, placing each solver's results below its own directory.
int main(int argc, char** argv)
{
    try
    {
        if (argc != 3)
        {
            throw std::invalid_argument("Usage: sphJet all|horizontal|gravity|fixed|free|restart|multiple OUTPUT_ROOT");
        }
        const std::string_view requested = argv[1];
        bool found = false;
        std::cout << std::setprecision(12);
        for (const auto name : k_cases)
        {
            if (requested == "all" || requested == name)
            {
                found = true;
                const auto directory = fs::absolute(argv[2]) / std::string(name);
                if (name == "restart")
                {
                    compareRestart(directory);
                    continue;
                }
                if (name == "fixed")
                {
                    for (const Real spacing : {0.010, 0.005})
                    {
                        JetCase coarse(name, directory / (spacing == 0.010 ? "10mm" : "5mm"), spacing);
                        coarse.configure();
                        coarse.advance(1080);
                        coarse.evaluate();
                    }
                }
                const bool plate = name == "fixed" || name == "free";
                JetCase solver(name, directory, plate ? 0.004 : k_spacing);
                solver.configure();
                solver.advance(plate ? 1080 : name == "multiple" ? 720 : k_flightSteps);
                solver.evaluate();
            }
        }
        require(found, "Unknown jet validation case.");
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
