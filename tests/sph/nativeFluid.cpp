/// @file nativeFluid.cpp
#include "TemporaryWorkingDirectory.h"

#include "math/Constants.h"
#include "sph/SPHBackend.h"
#include "sph/output/SPHFastStart.h"
#include "sph/output/SPHOutput.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace
{
    using namespace fundem;

    constexpr Real k_spacing = 0.05;
    constexpr Real k_referenceDensity = 1000;
    constexpr Real k_mass = k_referenceDensity * k_spacing * k_spacing * k_spacing;
    const FluidProperties k_properties{k_spacing, 1.3 * k_spacing, k_referenceDensity, 20, 0.001};
    const FluidConfig k_config{{-1, -1, -1}, {1, 1, 1}, k_properties, 1};

    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    std::vector<FluidParticleInput> makeFluid()
    {
        constexpr int particlesPerAxis = 10;
        std::vector<FluidParticleInput> fluid;
        fluid.reserve(particlesPerAxis * particlesPerAxis * particlesPerAxis);
        for (int z = 0; z < particlesPerAxis; ++z)
        {
            for (int y = 0; y < particlesPerAxis; ++y)
            {
                for (int x = 0; x < particlesPerAxis; ++x)
                {
                    fluid.push_back({k_spacing * Vec3{x + 0.5, y + 0.5, z + 0.5},
                                     {0.1, 0, 0}, k_mass, k_referenceDensity, std::nullopt});
                }
            }
        }
        fluid.front().properties_ = k_properties;
        return fluid;
    }

    SPHCouplingResult checkNativeFluid(const std::vector<FluidParticleInput>& particles, int cpuThreadCount)
    {
        constexpr Real timeOrigin = 0.25;
        SPHBackend backend;
        require(!backend.isInitialized(), "A new backend already has native state.");
        backend.initialize(k_config, particles, {}, {}, {0, -9.81, 0}, timeOrigin, cpuThreadCount);
        require(backend.isInitialized(), "The native body was not initialized.");
        require(backend.result().acceptedTime_ == timeOrigin && backend.result().positionCommitTime_ == timeOrigin,
                "Initial clocks must retain the DEM time origin.");
        require(backend.result().fluid_.size() == particles.size() && backend.result().wallLoads_.empty(),
                "The initialized snapshot has the wrong particle or wall count.");
        for (std::size_t id = 0; id < particles.size(); ++id)
        {
            const auto& row = backend.result().fluid_[id];
            require(row.originalId_ == id && row.position_ == particles[id].position_ &&
                        row.velocity_ == particles[id].velocity_,
                    "Native initialization changed the order or kinematics of the fluid inputs.");
        }

        const Real dt = backend.prepareAcousticStep({});
        require(std::isfinite(dt) && dt > 0 && backend.preparedAcousticTimeStep() == dt,
                "The native backend did not prepare a positive acoustic step.");
        require(backend.result().acceptedTime_ == timeOrigin, "Preparation prematurely advanced the published time.");
        bool rejectedEarly = false;
        try
        {
            backend.advancePreparedStep(timeOrigin + 0.5 * dt);
        }
        catch (const std::invalid_argument&)
        {
            rejectedEarly = true;
        }
        require(rejectedEarly && backend.preparedAcousticTimeStep() == dt &&
                    backend.result().acceptedTime_ == timeOrigin,
                "An early DEM endpoint must leave the prepared interval unconsumed.");
        backend.advancePreparedStep(timeOrigin + dt);
        require(!backend.preparedAcousticTimeStep() && backend.result().acceptedTime_ == timeOrigin + dt,
                "The native step did not publish and consume its pending interval.");

        for (int step = 0; step < 100 && backend.result().positionCommitTime_ == timeOrigin; ++step)
        {
            const Real nextDt = backend.prepareAcousticStep({});
            backend.advancePreparedStep(backend.result().acceptedTime_ + nextDt);
        }
        const auto& result = backend.result();
        require(result.positionCommitTime_ > timeOrigin && result.positionCommitTime_ <= result.acceptedTime_,
                "Native advection did not commit fluid positions.");
        for (std::size_t id = 0; id < result.fluid_.size(); ++id)
        {
            const auto& row = result.fluid_[id];
            require(row.originalId_ == id && row.position_.y < particles[id].position_.y && row.velocity_.y < 0,
                    "The original particle mapping or native gravity update did not survive advection.");
        }

        return result;
    }

    /// Both neighbor lists must follow the frozen wall geometry while velocities remain live.
    void checkMovingWallWindow()
    {
        const Real h = k_properties.smoothingLength_;
        const FluidParticleInput fluid{{}, {}, k_mass, k_referenceDensity, std::nullopt};
        const WallSample sample{0, {}, {0, 1, 0}, k_spacing * k_spacing * k_spacing, true};
        WallMotion wall;
        wall.position_.y = -1.89 * h;
        SPHBackend backend;
        backend.initialize(k_config, {fluid}, {sample}, {wall}, {}, 0, 1);
        SPHBackendFastStartData checkpoint;
        for (const bool inside : {false, true, false})
        {
            wall.position_.y = (inside ? -1.89 : -2.01) * h;
            const Vec3 windowPosition = wall.position_;
            const std::size_t neighborCount = inside ? 1 : 0;
            int steps = 0;
            do
            {
                require(++steps <= 32, "The moving wall window did not close.");
                const Real dt = backend.prepareAcousticStep({wall});
                backend.captureFastStart(checkpoint);
                const auto& group = checkpoint.movingWall_;
                const auto& row = group.rows_.at(0);
                require(row.position_ == windowPosition && row.velocity_ == wall.linearVelocity_,
                        "The wall geometry moved before the window closed or the velocity was frozen.");
                require(group.fluidToWall_.neighbors_.size() == neighborCount &&
                            group.wallToFluid_.neighbors_.size() == neighborCount,
                        "The two wall relations did not track the same kernel support.");
                backend.advancePreparedStep(backend.acceptedTime() + dt);
                // Cross the 2h cutoff before the next acoustic step.
                wall.position_.y = (inside ? -2.01 : -1.89) * h;
                wall.linearVelocity_.y = inside ? -0.5 : 0.5;
            } while (backend.result().positionCommitTime_ < backend.acceptedTime());
            require(steps > 1, "The fixture needs an acoustic step inside the advection window.");
            backend.captureFastStart(checkpoint);
            require(checkpoint.movingWall_.fluidToWall_.neighbors_.empty() &&
                        checkpoint.movingWall_.wallToFluid_.neighbors_.empty(),
                    "A closed advection window retained obsolete wall neighbors.");
        }

        WallMotion rotor;
        rotor.position_.y = -0.5;
        rotor.angularVelocity_.z = 100;
        WallSample tip = sample;
        tip.localPosition_.x = 0.25;
        SPHBackend rotating;
        rotating.initialize(k_config, {fluid}, {tip, sample}, {rotor}, {}, 0, 1);
        const Real dt = rotating.prepareAcousticStep({rotor});
        rotating.captureFastStart(checkpoint);
        // The outer sample travels at 25 m/s even though the final sample is at the rotation center.
        const Real tipLimit = 0.25 * h / 25;
        require(std::abs(dt - tipLimit) < 1.e-12 && std::abs(checkpoint.advectionTimeStep_ - tipLimit) < 1.e-12,
                "The largest wall lever arm must limit both acoustic and advection steps.");

        // A rapid start can shorten the limit below the time already spent in the window.
        rotor.angularVelocity_ = {};
        SPHBackend accelerating;
        accelerating.initialize(k_config, {fluid}, {tip}, {rotor}, {}, 0, 1);
        const Real firstStep = accelerating.prepareAcousticStep({rotor});
        accelerating.advancePreparedStep(firstStep);
        rotor.angularVelocity_.z = 100;
        const Real limitedStep = accelerating.prepareAcousticStep({rotor});
        accelerating.captureFastStart(checkpoint);
        SPHBackend resumed;
        resumed.restoreFastStart(checkpoint, 1);
        resumed.advancePreparedStep(firstStep + limitedStep);
        require(resumed.result().positionCommitTime_ == resumed.acceptedTime(),
                "A rapid wall acceleration did not close the restored window at the next step.");
    }

    /// A jet activated at time zero needs both fluid and fixed-wall neighbors on its first step.
    void checkInitialJetRelations()
    {
        const FluidJet jet{{}, {1, 0, 0}, 0.5 * k_spacing, 1, 0, 5 * k_spacing};
        const WallSample sample{0, {-0.5 * k_spacing, -k_spacing, 0}, {0, 1, 0},
                                k_spacing * k_spacing * k_spacing, false};
        const WallMotion wall{};
        SPHBackend backend;
        backend.initialize(k_config, {}, {sample}, {wall}, {}, 0, 1, {jet});
        SPHBackendFastStartData saved;
        backend.captureFastStart(saved);
        require(!saved.fluid_.empty() && saved.published_.fluid_.front().isJetInlet_ &&
                    saved.innerRelation_.neighbors_.empty(),
                "The initial jet snapshot must contain the active rows before their first neighbor search.");
        backend.prepareAcousticStep({wall});
        backend.captureFastStart(saved);
        require(!saved.innerRelation_.neighbors_.empty() &&
                    !saved.fixedWall_.fluidToWall_.neighbors_.empty() &&
                    !saved.fixedWall_.wallToFluid_.neighbors_.empty(),
                "The first jet window must have both directions of the fixed-wall interaction.");
    }

    /// Header-only initialization, nonconsecutive DEM rows and a duplicate append share one CSV.
    void checkWallLoadBindings()
    {
        const std::vector<SPHFastStartBinding> bindings{{7, 1, false}, {2, 0, true}};
        const std::vector<WallLoad> loads(bindings.size());
        constexpr const char* k_path = "diagnostics/wall_loads.csv";
        writeSPHWallLoads(k_path, {}, bindings, 0, 0);
        writeSPHWallLoads(k_path, loads, bindings, 1, 0.5);
        writeSPHWallLoads(k_path, loads, bindings, 1, 0.5);
        std::ifstream stream(k_path);
        std::string row;
        require(std::getline(stream, row) && row.rfind("step,", 0) == 0 &&
                    std::getline(stream, row) && row.rfind("1,0.5,7,", 0) == 0 &&
                    std::getline(stream, row) && row.rfind("1,0.5,2,", 0) == 0 && !std::getline(stream, row),
                "Wall-load output must preserve binding order and ignore repeated positive steps.");
    }

    /// A pending window and its checkpoint must expose the same endpoint as an immediate read.
    void checkDeferredFluidRead(std::vector<FluidParticleInput> particles)
    {
        auto config = k_config;
        config.referenceVelocity_ = k_properties.soundSpeed_;
        for (auto& particle : particles)
        {
            particle.velocity_ = -particle.position_;
        }
        SPHBackend immediate;
        SPHBackend deferred;
        for (auto* backend : {&immediate, &deferred})
        {
            backend->initialize(config, particles, {}, {}, {}, 0, 1);
            const Real dt = backend->prepareAcousticStep({});
            backend->advancePreparedStep(dt);
        }
        const auto& accepted = immediate.result();
        require(accepted.positionCommitTime_ == accepted.acceptedTime_,
                "The next preparation must begin a new advection window.");
        SPHBackendFastStartData closed;
        immediate.captureFastStart(closed);
        require(closed.innerRelation_.neighbors_.empty() &&
                    closed.innerRelation_.offsets_ == std::vector<std::size_t>(particles.size() + 1, 0),
                "A closed fluid window must save an empty relation with one offset per row and a sentinel.");
        SPHBackend rebuilt;
        rebuilt.restoreFastStart(closed, 1);
        const Real nextDt = deferred.prepareAcousticStep({});
        require(rebuilt.prepareAcousticStep({}) == nextDt, "Rebuilding the saved relations changed the acoustic step.");
        SPHBackendFastStartData pending;
        deferred.captureFastStart(pending);
        require(!pending.innerRelation_.neighbors_.empty(), "A prepared step dropped its active fluid neighbors.");
        SPHBackend restored;
        restored.restoreFastStart(pending, 1);
        const auto& resumed = restored.result();
        require(resumed.acceptedTime_ == accepted.acceptedTime_ && resumed.fluid_.size() == particles.size(),
                "Preparing the next step changed the accepted snapshot.");
        for (std::size_t id = 0; id < particles.size(); ++id)
        {
            const auto& expected = accepted.fluid_[id];
            const auto& actual = resumed.fluid_[id];
            require(actual.originalId_ == id && actual.position_ == expected.position_ &&
                        actual.velocity_ == expected.velocity_ && actual.density_ == expected.density_ &&
                        actual.pressure_ == expected.pressure_,
                    "A pending window overwrote the last accepted fluid state.");
            // The fixture uses a positive reference density and the native weakly compressible fluid law.
            const Real pressure = k_referenceDensity * k_properties.soundSpeed_ * k_properties.soundSpeed_ *
                                  (actual.density_ / k_referenceDensity - 1);
            require(std::abs(actual.pressure_ - pressure) < 1.e-9,
                    "Pressure and density must describe the same accepted endpoint.");
        }

        restored.advancePreparedStep(accepted.acceptedTime_ + nextDt);
        rebuilt.advancePreparedStep(accepted.acceptedTime_ + nextDt);
        const auto& rebuiltRows = rebuilt.result().fluid_;
        SPHBackendFastStartData advanced;
        restored.captureFastStart(advanced);
        const auto& restoredRows = advanced.published_.fluid_;
        for (std::size_t id = 0; id < particles.size(); ++id)
        {
            const auto& actual = rebuiltRows.at(id);
            const auto& expected = restoredRows.at(id);
            require(actual.position_ == expected.position_ && actual.velocity_ == expected.velocity_ &&
                        actual.density_ == expected.density_ && actual.pressure_ == expected.pressure_,
                    "Rebuilding closed-window relations changed the accepted fluid state.");
        }
        require(advanced.published_.acceptedTime_ == accepted.acceptedTime_ + nextDt &&
                    advanced.published_.fluid_.front().position_ != accepted.fluid_.front().position_,
                "A checkpoint without an intervening result read retained the previous observations.");
    }

    void checkParticleSorting(std::vector<FluidParticleInput> particles)
    {
        constexpr int k_sortCommit = 100;
        constexpr Real k_positionTolerance = 2.e-5;
        constexpr Real k_velocityTolerance = 1.e-7;
        auto config = k_config;
        // A reference speed equal to the sound speed makes each acoustic step commit advection.
        config.referenceVelocity_ = k_properties.soundSpeed_;

        // Reverse input order and separate the rows beyond kernel support for analytical trajectories.
        std::reverse(particles.begin(), particles.end());
        for (std::size_t id = 0; id < particles.size(); ++id)
        {
            auto& particle = particles[id];
            particle.position_ = 3 * particle.position_ - Vec3{0.75, 0.75, 0.75};
            particle.velocity_.x += 1.e-5 * static_cast<Real>(id);
            particle.mass_ *= 1 + 0.015 * static_cast<Real>(id);
        }

        SPHBackend backend;
        SPHBackend restored;
        backend.initialize(config, particles, {}, {}, {}, 0, 4);
        for (int commit = 1; commit <= k_sortCommit + 1; ++commit)
        {
            const Real startTime = backend.acceptedTime();
            const Real dt = backend.prepareAcousticStep({});
            backend.advancePreparedStep(startTime + dt);
            const auto& snapshot = backend.result();
            if (commit == k_sortCommit)
            {
                SPHBackendFastStartData checkpoint;
                backend.captureFastStart(checkpoint);
                for (const auto& row : checkpoint.fluid_)
                {
                    require(snapshot.fluid_.at(row.originalId_).density_ == row.compression_ * k_referenceDensity,
                            "Sorted endpoint density no longer follows the original fluid particle ID.");
                }
                restored.restoreFastStart(checkpoint, 4);
            }
            else if (commit == k_sortCommit + 1)
            {
                require(restored.prepareAcousticStep({}) == dt,
                        "A restored sorted fluid chose a different acoustic interval.");
                restored.advancePreparedStep(startTime + dt);
                const auto& continued = restored.result();
                require(continued.acceptedTime_ == snapshot.acceptedTime_ &&
                            continued.positionCommitTime_ == snapshot.positionCommitTime_ &&
                            continued.fluid_.size() == snapshot.fluid_.size(),
                        "A restored sorted fluid changed the clocks or particle count.");
                for (std::size_t index = 0; index < snapshot.fluid_.size(); ++index)
                {
                    const auto& actual = continued.fluid_[index];
                    const auto& expected = snapshot.fluid_[index];
                    require(actual.originalId_ == expected.originalId_ && actual.position_ == expected.position_ &&
                                actual.velocity_ == expected.velocity_ && actual.density_ == expected.density_ &&
                                actual.pressure_ == expected.pressure_,
                            "A restored sorted fluid changed the first continued particle state.");
                }
            }

            const Real positionTime = snapshot.positionCommitTime_;
            require(positionTime == snapshot.acceptedTime_ && positionTime > startTime,
                    "Each step in the sorting fixture must commit the fluid positions.");
            if (commit < k_sortCommit - 1)
            {
                continue;
            }

            require(snapshot.fluid_.size() == particles.size(), "Particle sorting changed the particle count.");
            for (std::size_t id = 0; id < particles.size(); ++id)
            {
                const auto& row = snapshot.fluid_[id];
                const auto& initial = particles[id];
                const Vec3 expectedPosition = initial.position_ + positionTime * initial.velocity_;
                require(row.originalId_ == id && isFinite(row.position_) &&
                            std::isfinite(row.density_) && row.density_ > 0 && std::isfinite(row.pressure_) &&
                            norm(row.position_ - expectedPosition) <= k_positionTolerance &&
                            norm(row.velocity_ - initial.velocity_) <= k_velocityTolerance,
                        "Native snapshots must preserve finite states and particle identity across sorting.");
            }
        }
    }

    void checkInvalidFluidProperties(std::vector<FluidParticleInput> particles)
    {
        auto config = k_config;
        const auto requireRejected = [&](const char* message)
        {
            SPHBackend backend;
            bool rejected = false;
            try
            {
                backend.initialize(config, particles, {}, {}, {}, 0, 1);
            }
            catch (const std::invalid_argument&)
            {
                rejected = true;
            }
            require(rejected && !backend.isInitialized(), message);
        };

        particles.back().properties_ = k_properties;
        particles.back().properties_->soundSpeed_ = 21;
        requireRejected("One native fluid body must reject inconsistent sound speeds.");

        // Give the second half of the fluid block a different, individually valid coefficient.
        particles.front().properties_.reset();
        config.defaultProperties_.surfaceTension_ = 0.072;
        for (std::size_t index = particles.size() / 2; index < particles.size(); ++index)
        {
            particles[index].properties_ = k_properties;
            particles[index].properties_->surfaceTension_ = 0.05;
        }
        requireRejected("One native fluid body must reject different surface tensions across fluid blocks.");

        // Only default material rows remain, so a mismatch cannot mask an invalid coefficient.
        particles.resize(particles.size() / 2);
        for (Real value : {Real{-1}, std::numeric_limits<Real>::infinity(), std::numeric_limits<Real>::quiet_NaN()})
        {
            config.defaultProperties_.surfaceTension_ = value;
            requireRejected("The surface tension must be finite and nonnegative.");
        }
    }

    /// A large coefficient makes capillary stability more restrictive than the sound-speed limit.
    void checkCapillaryStep(std::vector<FluidParticleInput> particles)
    {
        auto config = k_config;
        particles.front().properties_.reset();
        config.defaultProperties_.surfaceTension_ = 1.e6;
        SPHBackend backend;
        backend.initialize(config, particles, {}, {}, {}, 0, 1);
        const Real h = k_properties.smoothingLength_;
        const Real limit = 0.6 * std::sqrt(k_referenceDensity * h * h * h /
                                           (k_twoPi * config.defaultProperties_.surfaceTension_));
        const Real step = backend.prepareAcousticStep({});
        SPHBackendFastStartData checkpoint;
        backend.captureFastStart(checkpoint);
        require(step == limit && checkpoint.advectionTimeStep_ == limit,
                "Capillary stability must bound the acoustic step and advection window.");
    }

    /// Independently check two separated asymmetric drops so opposite net forces cannot cancel globally.
    void checkFreeDropMomentum()
    {
        auto config = k_config;
        config.defaultProperties_.surfaceTension_ = 0.072;
        std::vector<FluidParticleInput> particles;
        for (const int sign : {-1, 1})
        {
            for (int i = 0; i < 10; ++i)
            {
                for (int j = 0; i + j < 10; ++j)
                {
                    for (int k = 0; i + j + k < 10; ++k)
                    {
                        const Vec3 point = (sign * k_spacing) * Vec3{4.0 + i, 0.5 + j, 0.5 + k};
                        particles.push_back({point, {}, k_mass, k_referenceDensity, {}});
                    }
                }
            }
        }
        SPHBackend backend;
        backend.initialize(config, particles, {}, {}, {}, 0, 1);
        backend.prepareAcousticStep({});
        SPHBackendFastStartData saved;
        backend.captureFastStart(saved);
        for (const int sign : {-1, 1})
        {
            Vec3 total{};
            Real magnitude = 0;
            for (const auto& row : saved.fluid_)
            {
                if (sign * row.position_.x > 0)
                {
                    total += row.previousSurfaceTensionForce_;
                    magnitude += norm(row.previousSurfaceTensionForce_);
                }
            }
            require(magnitude > 0 && norm(total) < 1.e-12 * magnitude,
                    "An isolated asymmetric drop acquired a net capillary force.");
        }
        saved.config_.defaultProperties_.surfaceTension_ = 0;
        saved.properties_.surfaceTension_ = 0;
        bool rejected = false;
        try
        {
            SPHBackend::validateFastStart(saved);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        require(rejected, "A disabled checkpoint retained a nonzero capillary force.");
        SPHBackend fresh;
        rejected = false;
        try
        {
            fresh.restoreFastStart(saved, 1);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        require(rejected && !fresh.isInitialized(), "Standalone native restore must still validate its input.");
    }

    void checkThreadCounts(const SPHCouplingResult& singleThread, const SPHCouplingResult& fourThreads)
    {
        require(std::abs(singleThread.acceptedTime_ - fourThreads.acceptedTime_) < 1.e-12 &&
                    singleThread.fluid_.size() == fourThreads.fluid_.size(),
                "CPU thread counts produced different accepted intervals or particle populations.");
        for (std::size_t id = 0; id < singleThread.fluid_.size(); ++id)
        {
            const auto& first = singleThread.fluid_[id];
            const auto& second = fourThreads.fluid_[id];
            // Native parallel cell and relation updates can change the accumulation order.
            require(norm(first.position_ - second.position_) < 1.e-10 &&
                        norm(first.velocity_ - second.velocity_) < 1.e-10 &&
                        std::abs(first.density_ - second.density_) < 1.e-8 &&
                        std::abs(first.pressure_ - second.pressure_) < 1.e-4,
                    "The 1- and 4-thread native particle states differ beyond rounding tolerance.");
        }
    }
} // namespace

int main()
{
    try
    {
        const fundem::test::TemporaryWorkingDirectory workingDirectory;
        const auto particles = makeFluid();
        const auto singleThread = checkNativeFluid(particles, 1);
        const auto fourThreads = checkNativeFluid(particles, 4);
        checkThreadCounts(singleThread, fourThreads);
        checkMovingWallWindow();
        checkInitialJetRelations();
        checkWallLoadBindings();
        checkDeferredFluidRead(particles);
        checkParticleSorting(particles);
        checkInvalidFluidProperties(particles);
        checkCapillaryStep(particles);
        checkFreeDropMomentum();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
