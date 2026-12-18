/// @file nativeFluid.cpp
#include "TemporaryWorkingDirectory.h"

#include "math/Constants.h"
#include "sph/SPHBackend.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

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
        fluid.front().properties = k_properties;
        return fluid;
    }

    SPHCouplingResult checkNativeFluid(const std::vector<FluidParticleInput>& particles, int cpuThreadCount)
    {
        constexpr Real timeOrigin = 0.25;
        SPHBackend backend;
        require(!backend.isInitialized(), "A new backend already has native state.");
        backend.initialize(k_config, particles, {}, {}, {0, -9.81, 0}, timeOrigin, cpuThreadCount);
        require(backend.isInitialized(), "The native body was not initialized.");
        require(backend.result().acceptedTime == timeOrigin && backend.result().positionCommitTime == timeOrigin,
                "Initial clocks must retain the DEM time origin.");
        require(backend.result().fluid.size() == particles.size() && backend.result().wallLoads.empty(),
                "The initialized snapshot has the wrong particle or wall count.");
        for (std::size_t id = 0; id < particles.size(); ++id)
        {
            const auto& row = backend.result().fluid[id];
            require(row.originalId == id && row.position == particles[id].position &&
                        row.velocity == particles[id].velocity,
                    "Native initialization changed the order or kinematics of the fluid inputs.");
        }

        const Real dt = backend.prepareAcousticStep({});
        require(std::isfinite(dt) && dt > 0 && backend.preparedAcousticTimeStep() == dt,
                "The native backend did not prepare a positive acoustic step.");
        require(backend.result().acceptedTime == timeOrigin, "Preparation prematurely advanced the published time.");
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
                    backend.result().acceptedTime == timeOrigin,
                "An early DEM endpoint must leave the prepared interval unconsumed.");
        backend.advancePreparedStep(timeOrigin + dt);
        require(!backend.preparedAcousticTimeStep() && backend.result().acceptedTime == timeOrigin + dt,
                "The native step did not publish and consume its pending interval.");

        for (int step = 0; step < 100 && backend.result().positionCommitTime == timeOrigin; ++step)
        {
            const Real nextDt = backend.prepareAcousticStep({});
            backend.advancePreparedStep(backend.result().acceptedTime + nextDt);
        }
        const auto& result = backend.result();
        require(result.positionCommitTime > timeOrigin && result.positionCommitTime <= result.acceptedTime,
                "Native advection did not commit fluid positions.");
        for (std::size_t id = 0; id < result.fluid.size(); ++id)
        {
            const auto& row = result.fluid[id];
            require(row.originalId == id && row.position.y < particles[id].position.y && row.velocity.y < 0,
                    "The original particle mapping or native gravity update did not survive advection.");
        }

        return result;
    }

    /// Both neighbor lists must follow the frozen wall geometry while velocities remain live.
    void checkMovingWallWindow()
    {
        const Real h = k_properties.smoothingLength;
        const FluidParticleInput fluid{{}, {}, k_mass, k_referenceDensity, std::nullopt};
        const WallSample sample{0, {}, {0, 1, 0}, k_spacing * k_spacing * k_spacing, true};
        WallMotion wall;
        wall.position.y = -1.89 * h;
        SPHBackend backend;
        backend.initialize(k_config, {fluid}, {sample}, {wall}, {}, 0, 1);
        SPHBackendFastStartData checkpoint;
        for (const bool inside : {false, true, false})
        {
            wall.position.y = (inside ? -1.89 : -2.01) * h;
            const Vec3 windowPosition = wall.position;
            const std::size_t neighborCount = inside ? 1 : 0;
            int steps = 0;
            do
            {
                require(++steps <= 32, "The moving wall window did not close.");
                const Real dt = backend.prepareAcousticStep({wall});
                backend.captureFastStart(checkpoint);
                const auto& group = checkpoint.movingWall;
                const auto& row = group.rows.at(0);
                require(row.position == windowPosition && row.velocity == wall.linearVelocity,
                        "The wall geometry moved before the window closed or the velocity was frozen.");
                require(group.fluidToWall.neighbors.size() == neighborCount &&
                            group.wallToFluid.neighbors.size() == neighborCount,
                        "The two wall relations did not track the same kernel support.");
                backend.advancePreparedStep(backend.acceptedTime() + dt);
                // Cross the 2h cutoff before the next acoustic step.
                wall.position.y = (inside ? -2.01 : -1.89) * h;
                wall.linearVelocity.y = inside ? -0.5 : 0.5;
            } while (backend.result().positionCommitTime < backend.acceptedTime());
            require(steps > 1, "The fixture needs an acoustic step inside the advection window.");
        }

        WallMotion rotor;
        rotor.position.y = -0.5;
        rotor.angularVelocity.z = 100;
        WallSample tip = sample;
        tip.localPosition.x = 0.25;
        SPHBackend rotating;
        rotating.initialize(k_config, {fluid}, {tip, sample}, {rotor}, {}, 0, 1);
        const Real dt = rotating.prepareAcousticStep({rotor});
        rotating.captureFastStart(checkpoint);
        // The outer sample travels at 25 m/s even though the final sample is at the rotation center.
        const Real tipLimit = 0.25 * h / 25;
        require(std::abs(dt - tipLimit) < 1.e-12 && std::abs(checkpoint.advectionTimeStep - tipLimit) < 1.e-12,
                "The largest wall lever arm must limit both acoustic and advection steps.");

        // A rapid start can shorten the limit below the time already spent in the window.
        rotor.angularVelocity = {};
        SPHBackend accelerating;
        accelerating.initialize(k_config, {fluid}, {tip}, {rotor}, {}, 0, 1);
        const Real firstStep = accelerating.prepareAcousticStep({rotor});
        accelerating.advancePreparedStep(firstStep);
        rotor.angularVelocity.z = 100;
        const Real limitedStep = accelerating.prepareAcousticStep({rotor});
        accelerating.captureFastStart(checkpoint);
        SPHBackend resumed;
        resumed.restoreFastStart(checkpoint, 1);
        resumed.advancePreparedStep(firstStep + limitedStep);
        require(resumed.result().positionCommitTime == resumed.acceptedTime(),
                "A rapid wall acceleration did not close the restored window at the next step.");
    }

    /// A pending window and its checkpoint must expose the same endpoint as an immediate read.
    void checkDeferredFluidRead(std::vector<FluidParticleInput> particles)
    {
        auto config = k_config;
        config.referenceVelocity = k_properties.soundSpeed;
        for (auto& particle : particles)
        {
            particle.velocity = -particle.position;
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
        require(accepted.positionCommitTime == accepted.acceptedTime,
                "The next preparation must begin a new advection window.");
        const Real nextDt = deferred.prepareAcousticStep({});
        SPHBackendFastStartData pending;
        deferred.captureFastStart(pending);
        SPHBackend restored;
        restored.restoreFastStart(pending, 1);
        const auto& resumed = restored.result();
        require(resumed.acceptedTime == accepted.acceptedTime && resumed.fluid.size() == particles.size(),
                "Preparing the next step changed the accepted snapshot.");
        for (std::size_t id = 0; id < particles.size(); ++id)
        {
            const auto& expected = accepted.fluid[id];
            const auto& actual = resumed.fluid[id];
            require(actual.originalId == id && actual.position == expected.position && actual.velocity == expected.velocity &&
                        actual.density == expected.density && actual.pressure == expected.pressure,
                    "A pending window overwrote the last accepted fluid state.");
            // The fixture uses a positive reference density and the native weakly compressible fluid law.
            const Real pressure = k_referenceDensity * k_properties.soundSpeed * k_properties.soundSpeed *
                                  (actual.density / k_referenceDensity - 1);
            require(std::abs(actual.pressure - pressure) < 1.e-9,
                    "Pressure and density must describe the same accepted endpoint.");
        }

        restored.advancePreparedStep(accepted.acceptedTime + nextDt);
        SPHBackendFastStartData advanced;
        restored.captureFastStart(advanced);
        require(advanced.published.acceptedTime == accepted.acceptedTime + nextDt &&
                    advanced.published.fluid.front().position != accepted.fluid.front().position,
                "A checkpoint without an intervening result read retained the previous observations.");
    }

    void checkParticleSorting(std::vector<FluidParticleInput> particles)
    {
        constexpr int k_sortCommit = 100;
        constexpr Real k_positionTolerance = 2.e-5;
        constexpr Real k_velocityTolerance = 1.e-7;
        auto config = k_config;
        // A reference speed equal to the sound speed makes each acoustic step commit advection.
        config.referenceVelocity = k_properties.soundSpeed;

        // Reverse input order and separate the rows beyond kernel support for analytical trajectories.
        std::reverse(particles.begin(), particles.end());
        for (std::size_t id = 0; id < particles.size(); ++id)
        {
            auto& particle = particles[id];
            particle.position = 3 * particle.position - Vec3{0.75, 0.75, 0.75};
            particle.velocity.x += 1.e-5 * static_cast<Real>(id);
            particle.mass *= 1 + 0.015 * static_cast<Real>(id);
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
                for (const auto& row : checkpoint.fluid)
                {
                    require(snapshot.fluid.at(row.originalId).density == row.compression * k_referenceDensity,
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
                require(continued.acceptedTime == snapshot.acceptedTime &&
                            continued.positionCommitTime == snapshot.positionCommitTime &&
                            continued.fluid.size() == snapshot.fluid.size(),
                        "A restored sorted fluid changed the clocks or particle count.");
                for (std::size_t index = 0; index < snapshot.fluid.size(); ++index)
                {
                    const auto& actual = continued.fluid[index];
                    const auto& expected = snapshot.fluid[index];
                    require(actual.originalId == expected.originalId && actual.position == expected.position &&
                                actual.velocity == expected.velocity && actual.density == expected.density &&
                                actual.pressure == expected.pressure,
                            "A restored sorted fluid changed the first continued particle state.");
                }
            }

            const Real positionTime = snapshot.positionCommitTime;
            require(positionTime == snapshot.acceptedTime && positionTime > startTime,
                    "Each step in the sorting fixture must commit the fluid positions.");
            if (commit < k_sortCommit - 1)
            {
                continue;
            }

            require(snapshot.fluid.size() == particles.size(), "Particle sorting changed the particle count.");
            for (std::size_t id = 0; id < particles.size(); ++id)
            {
                const auto& row = snapshot.fluid[id];
                const auto& initial = particles[id];
                const Vec3 expectedPosition = initial.position + positionTime * initial.velocity;
                require(row.originalId == id && isFinite(row.position) &&
                            std::isfinite(row.density) && row.density > 0 && std::isfinite(row.pressure) &&
                            norm(row.position - expectedPosition) <= k_positionTolerance &&
                            norm(row.velocity - initial.velocity) <= k_velocityTolerance,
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

        particles.back().properties = k_properties;
        particles.back().properties->soundSpeed = 21;
        requireRejected("One native fluid body must reject inconsistent sound speeds.");

        // Give the second half of the fluid block a different, individually valid coefficient.
        particles.front().properties.reset();
        config.defaultProperties.surfaceTension = 0.072;
        for (std::size_t index = particles.size() / 2; index < particles.size(); ++index)
        {
            particles[index].properties = k_properties;
            particles[index].properties->surfaceTension = 0.05;
        }
        requireRejected("One native fluid body must reject different surface tensions across fluid blocks.");

        // Only default material rows remain, so a mismatch cannot mask an invalid coefficient.
        particles.resize(particles.size() / 2);
        for (Real value : {Real{-1}, std::numeric_limits<Real>::infinity(), std::numeric_limits<Real>::quiet_NaN()})
        {
            config.defaultProperties.surfaceTension = value;
            requireRejected("The surface tension must be finite and nonnegative.");
        }
    }

    /// A large coefficient makes capillary stability more restrictive than the sound-speed limit.
    void checkCapillaryStep(std::vector<FluidParticleInput> particles)
    {
        auto config = k_config;
        particles.front().properties.reset();
        config.defaultProperties.surfaceTension = 1.e6;
        SPHBackend backend;
        backend.initialize(config, particles, {}, {}, {}, 0, 1);
        const Real h = k_properties.smoothingLength;
        const Real limit = 0.6 * std::sqrt(k_referenceDensity * h * h * h /
                                           (k_twoPi * config.defaultProperties.surfaceTension));
        const Real step = backend.prepareAcousticStep({});
        SPHBackendFastStartData checkpoint;
        backend.captureFastStart(checkpoint);
        require(step == limit && checkpoint.advectionTimeStep == limit,
                "Capillary stability must bound the acoustic step and advection window.");
    }

    /// Independently check two separated asymmetric drops so opposite net forces cannot cancel globally.
    void checkFreeDropMomentum()
    {
        auto config = k_config;
        config.defaultProperties.surfaceTension = 0.072;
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
            for (const auto& row : saved.fluid)
            {
                if (sign * row.position.x > 0)
                {
                    total += row.previousSurfaceTensionForce;
                    magnitude += norm(row.previousSurfaceTensionForce);
                }
            }
            require(magnitude > 0 && norm(total) < 1.e-12 * magnitude,
                    "An isolated asymmetric drop acquired a net capillary force.");
        }
        saved.config.defaultProperties.surfaceTension = 0;
        saved.properties.surfaceTension = 0;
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
    }

    void checkThreadCounts(const SPHCouplingResult& singleThread, const SPHCouplingResult& fourThreads)
    {
        require(std::abs(singleThread.acceptedTime - fourThreads.acceptedTime) < 1.e-12 &&
                    singleThread.fluid.size() == fourThreads.fluid.size(),
                "CPU thread counts produced different accepted intervals or particle populations.");
        for (std::size_t id = 0; id < singleThread.fluid.size(); ++id)
        {
            const auto& first = singleThread.fluid[id];
            const auto& second = fourThreads.fluid[id];
            // Native parallel cell and relation updates can change the accumulation order.
            require(norm(first.position - second.position) < 1.e-10 &&
                        norm(first.velocity - second.velocity) < 1.e-10 &&
                        std::abs(first.density - second.density) < 1.e-8 &&
                        std::abs(first.pressure - second.pressure) < 1.e-4,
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
