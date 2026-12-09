/// @file nativeFluid.cpp
#include "TemporaryWorkingDirectory.h"

#include "sph/SPHBackend.h"

#include <algorithm>
#include <cmath>
#include <iostream>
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

    void checkInconsistentFluidProperties(std::vector<FluidParticleInput> mismatchedParticles)
    {
        auto properties = k_properties;
        properties.soundSpeed = 21;
        mismatchedParticles.back().properties = properties;
        SPHBackend incompatible;
        bool rejected = false;
        try
        {
            incompatible.initialize(k_config, mismatchedParticles, {}, {}, {}, 0, 1);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        require(rejected && !incompatible.isInitialized(),
                "One native fluid body must reject inconsistent particle properties before initialization.");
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
        checkParticleSorting(particles);
        checkInconsistentFluidProperties(particles);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
