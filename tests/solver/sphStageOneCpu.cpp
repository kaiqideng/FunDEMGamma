/// @file sphStageOneCpu.cpp
#include "solver/SPHSolverCpu.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace
{
    using namespace fundem;

    /// Throws std::runtime_error if the condition fails, including in Release builds.
    /// @param condition Expectation to verify.
    /// @param message Failure explanation.
    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    /// Throws std::runtime_error with the measured and expected values if they are outside the absolute tolerance.
    /// @param actual Measured value.
    /// @param expected Reference value in the same units as actual.
    /// @param tolerance Maximum absolute error in the same units as actual.
    /// @param message Failure explanation.
    void requireNear(Real actual, Real expected, Real tolerance, const char* message)
    {
        if (!(std::abs(actual - expected) <= tolerance))
        {
            std::ostringstream failure;
            failure << std::setprecision(16) << message << " Expected " << expected << ", got " << actual
                    << ", absolute tolerance " << tolerance << '.';
            throw std::runtime_error(failure.str());
        }
    }

    /// Returns the common fluid fixture values with zero dynamic viscosity.
    SPHParameters makeWaterParameters()
    {
        SPHParameters parameters;
        parameters.spacing = 0.01;
        parameters.smoothingLength = 0.013;
        parameters.referenceDensity = 1000;
        parameters.soundSpeed = 20;
        parameters.dynamicViscosity = 0;
        return parameters;
    }

    /// Configures the common domain, gravity, and reference speed before initialization.
    /// @param[in,out] fluid Standalone CPU solver to configure.
    /// @param gravity World gravity acceleration [m/s²].
    void configureFluidSolver(SPHSolverCpu& fluid, const Vec3& gravity = {})
    {
        fluid.setDomain({-0.25, -0.25, -0.25}, {0.25, 0.25, 0.25});
        fluid.setGravity(gravity);
        fluid.setReferenceVelocity(1);
    }

    /// Evaluates the three-dimensional Wendland C2 radial derivative for the reference pair [1/m⁴].
    /// @param distance Pair separation within the kernel support [m].
    /// @param smoothingLength Positive kernel length from the test fixture [m].
    Real computeReferenceWendlandRadialDerivative(Real distance, Real smoothingLength)
    {
        // The callers supply h = 0.013 or 0.026 m, and both h^4 and the factors 2, 16 and pi are positive.
        const Real q = distance / smoothingLength;
        return -105 * q * std::pow(1 - q / 2, 3) / (16 * k_pi * std::pow(smoothingLength, 4));
    }

    /// Checks interior gradient cancellation, truncated edge support, and stationarity throughout the lattice.
    void checkUniformStationaryLattice()
    {
        SPHSolverCpu fluid;
        configureFluidSolver(fluid);
        const auto parameters = makeWaterParameters();
        constexpr int k_halfWidth = 3;
        std::size_t centerParticleIndex = 0;
        std::size_t edgeParticleIndex = 0;
        for (int z = -k_halfWidth; z <= k_halfWidth; ++z)
        {
            for (int y = -k_halfWidth; y <= k_halfWidth; ++y)
            {
                for (int x = -k_halfWidth; x <= k_halfWidth; ++x)
                {
                    const Vec3 point = parameters.spacing * Vec3{Real(x), Real(y), Real(z)};
                    const auto index = fluid.addParticle(SPHParticle(point, parameters));
                    if (x == 0 && y == 0 && z == 0)
                    {
                        centerParticleIndex = index;
                    }
                    if (x == k_halfWidth && y == 0 && z == 0)
                    {
                        edgeParticleIndex = index;
                    }
                }
            }
        }
        fluid.initialize();
        fluid.advanceTo(0.0004);
        const auto& particles = fluid.particles();
        requireNear(norm(particles.host(centerParticleIndex).kernelGradientSum()),
                    0,
                    1.e-10,
                    "The central complete lattice stencil should cancel its kernel gradients.");
        require(norm(particles.host(edgeParticleIndex).kernelGradientSum()) > 1,
                "The finite lattice edge should have a nonzero kernel gradient sum.");
        Real maximumSpeed = 0;
        Real maximumPressure = 0;
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            const auto& particle = particles.host(i);
            maximumSpeed = std::max(maximumSpeed, norm(particle.velocity()));
            maximumPressure = std::max(maximumPressure, std::abs(particle.pressure()));
            requireNear(particle.density(),
                        parameters.referenceDensity,
                        1.e-10,
                        "A static zero-pressure lattice should preserve reference density.");
            requireNear(fluid.densitySummation().at(i),
                        parameters.referenceDensity,
                        1.e-10,
                        "Normalized density summation should return reference density even on a truncated stencil.");
        }
        requireNear(maximumSpeed, 0, 1.e-12, "A finite zero-pressure lattice should be at rest without gravity.");
        requireNear(maximumPressure, 0, 1.e-8, "The free surface should retain zero gauge pressure.");
        std::cout << "Stationary finite lattice: " << particles.size() << " particles, maximum speed " << maximumSpeed
                  << " m/s.\n";
    }

    /// Compares the velocity and position of an isolated particle with its analytical gravity trajectory.
    void checkUniformGravity()
    {
        SPHSolverCpu fluid;
        const Vec3 gravity{1.2, -2.1, -9.81};
        configureFluidSolver(fluid, gravity);
        const auto parameters = makeWaterParameters();
        const Vec3 position{0.02, -0.03, 0.08};
        const Vec3 velocity{0.11, -0.07, 0.04};
        SPHParticle particle(position, parameters);
        particle.setVelocity(velocity);
        fluid.addParticle(particle);
        fluid.initialize();

        constexpr Real k_firstStep = 0.00005;
        requireNear(fluid.step(k_firstStep), k_firstStep, 1.e-15, "The step should respect the requested duration.");
        requireNear(fluid.time(), k_firstStep, 1.e-15, "The clock must advance by the accepted step.");
        constexpr Real k_target = 0.00137;
        fluid.advanceTo(k_target);
        const auto& result = fluid.particles().host(0);
        const Vec3 expectedPosition = position + velocity * k_target + (0.5 * k_target * k_target) * gravity;
        const Vec3 expectedVelocity = velocity + k_target * gravity;
        requireNear(fluid.time(), k_target, 1.e-14, "An acoustic substep must reach the requested target exactly.");
        requireNear(norm(result.position() - expectedPosition), 0, 1.e-12, "Gravity displacement should be quadratic.");
        requireNear(
            norm(result.velocity() - expectedVelocity), 0, 1.e-12, "Gravity velocity should be linear in time.");
        requireNear(result.density(),
                    parameters.referenceDensity,
                    1.e-10,
                    "A lone particle should have no density change during free fall.");
        std::cout << "Gravity: velocity and position agree with the analytical trajectory at t = " << fluid.time()
                  << " s.\n";
    }

    /// Checks that the acoustic time step combines the minimum smoothing length and maximum signal speed.
    void checkGlobalAcousticLimit()
    {
        SPHSolverCpu fluid;
        configureFluidSolver(fluid);
        auto narrow = makeWaterParameters();
        narrow.smoothingLength = 0.013;
        narrow.soundSpeed = 10;
        auto wide = makeWaterParameters();
        wide.smoothingLength = 0.026;
        wide.soundSpeed = 80;
        fluid.addParticle(SPHParticle({-0.10, 0, 0}, narrow));
        fluid.addParticle(SPHParticle({0.10, 0, 0}, wide));
        fluid.initialize();

        constexpr Real k_expectedAcousticLimit = 0.0000975;
        const auto limits = fluid.timeStepLimits();
        requireNear(limits.acousticTimeStep,
                    k_expectedAcousticLimit,
                    1.e-15,
                    "Acoustic CFL must combine the smallest h and the largest signal speed across the fluid.");
        require(limits.advectionTimeStep > limits.acousticTimeStep,
                "The separated fixture should be limited by acoustics.");
        requireNear(fluid.step(0.01),
                    k_expectedAcousticLimit,
                    1.e-15,
                    "The accepted step must obey the global acoustic limit.");
        std::cout << "Mixed h and c acoustic limit: " << fluid.time() << " s.\n";
    }

    /// Repeats the same time-step query and checks that reading the limits leaves the clock unchanged.
    /// @param fluid Initialized solver whose completed state supplies the published limits.
    /// @param expected Reference acoustic and advection intervals [s].
    void checkPublishedTimeStepLimits(const SPHSolverCpu& fluid, const SPHSolverCpu::TimeStepLimits& expected)
    {
        const Real time = fluid.time();
        for (int query = 0; query < 2; ++query)
        {
            const auto actual = fluid.timeStepLimits();
            requireNear(actual.acousticTimeStep,
                        expected.acousticTimeStep,
                        1.e-15,
                        "The acoustic limit must reflect the current published state.");
            requireNear(actual.advectionTimeStep,
                        expected.advectionTimeStep,
                        1.e-15,
                        "The advection limit must reflect the current published state.");
            requireNear(fluid.time(), time, 0, "Reading the time-step limits must not change the clock.");
        }
    }

    /// Checks that viscosity limits the initial interval and particle speed limits the refreshed interval.
    void checkTimeStepLimitsAcrossAdvection()
    {
        constexpr Real k_gravityX = 100;
        constexpr Real k_firstInitialSpeed = 2.90;
        constexpr Real k_secondInitialSpeed = 2.40;
        SPHSolverCpu fluid;
        configureFluidSolver(fluid, {k_gravityX, 0, 0});
        auto narrow = makeWaterParameters();
        auto wide = makeWaterParameters();
        wide.spacing = 0.02;
        wide.smoothingLength = 0.026;
        wide.soundSpeed = 36;
        wide.dynamicViscosity = 39;
        SPHParticle first({-0.10, 0, 0}, narrow);
        SPHParticle second({0.10, 0, 0}, wide);
        first.setVelocity({k_firstInitialSpeed, 0, 0});
        second.setVelocity({k_secondInitialSpeed, 0, 0});
        fluid.addParticle(first);
        fluid.addParticle(second);
        fluid.initialize();

        const Real hMin = narrow.smoothingLength;
        // The minimum h and both reference densities are positive. The wider particle has the maximum viscosity.
        const Real viscousSpeed = wide.dynamicViscosity / (wide.referenceDensity * hMin);
        const Real accelerationSpeed = 2 * std::sqrt(hMin * k_gravityX);
        const auto checkCompletedState = [&]()
        {
            const auto& particles = fluid.particles();
            const Real firstSpeed = norm(particles.host(0).velocity());
            const Real secondSpeed = norm(particles.host(1).velocity());
            requireNear(firstSpeed,
                        k_firstInitialSpeed + k_gravityX * fluid.time(),
                        1.e-12,
                        "The first clock fixture particle must remain in isolated free fall.");
            requireNear(secondSpeed,
                        k_secondInitialSpeed + k_gravityX * fluid.time(),
                        1.e-12,
                        "The second clock fixture particle must remain in isolated free fall.");
            const Real acousticSpeed =
                std::max({narrow.soundSpeed + firstSpeed, wide.soundSpeed + secondSpeed, accelerationSpeed});
            const Real advectionSpeed = std::max({Real{1}, firstSpeed, secondSpeed, accelerationSpeed, viscousSpeed});
            // Acoustic speed is at least a positive sound speed; the reference speed keeps advection speed positive.
            const SPHSolverCpu::TimeStepLimits expected{0.6 * hMin / acousticSpeed, 0.25 * hMin / advectionSpeed};
            checkPublishedTimeStepLimits(fluid, expected);
            return expected;
        };

        const Real initialBudget = checkCompletedState().advectionTimeStep;
        requireNear(initialBudget,
                    0.0010833333333333333,
                    1.e-15,
                    "The initial advection budget must use the global viscous restriction.");
        constexpr Real k_clippedStep = 0.00005;
        requireNear(fluid.step(k_clippedStep),
                    k_clippedStep,
                    1.e-15,
                    "A requested step can end before the acoustic or advection limit.");
        for (int step = 0; step < 8 && fluid.time() < initialBudget - 1.e-15; ++step)
        {
            const auto limits = checkCompletedState();
            const Real remainder = initialBudget - fluid.time();
            requireNear(fluid.step(0.01),
                        std::min(limits.acousticTimeStep, remainder),
                        1.e-15,
                        "The step must use current acoustics and respect the original advection boundary.");
        }
        requireNear(fluid.time(), initialBudget, 1.e-15, "The old advection interval must end at its original budget.");
        const auto refreshed = checkCompletedState();
        require(refreshed.advectionTimeStep < initialBudget,
                "The accelerated narrower particle should overtake the initial viscosity restriction.");
        requireNear(fluid.step(0.01),
                    std::min(refreshed.acousticTimeStep, refreshed.advectionTimeStep),
                    1.e-15,
                    "A step after the boundary must schedule a fresh advection interval.");
        checkCompletedState();
        std::cout << "Time-step limits: initial viscosity budget " << initialBudget << " s, velocity-limited refresh "
                  << refreshed.advectionTimeStep << " s.\n";
    }

    /// Checks reciprocal support, pressure forces, and total momentum for particles with unequal properties.
    void checkAsymmetricSupportAndPressure()
    {
        SPHSolverCpu fluid;
        configureFluidSolver(fluid);
        auto narrow = makeWaterParameters();
        narrow.referenceDensity = 980;
        narrow.soundSpeed = 24;
        narrow.dynamicViscosity = 0.002;
        auto wide = makeWaterParameters();
        wide.spacing = 0.02;
        wide.smoothingLength = 0.026;
        wide.referenceDensity = 1100;
        wide.soundSpeed = 36;
        wide.dynamicViscosity = 0.017;
        constexpr Real k_distance = 0.04;
        constexpr Real k_densityOffset = 0.25;
        constexpr Real k_smallStep = 1.e-6;
        // The fixed divisor 2 places the pair symmetrically about the origin.
        SPHParticle left({-k_distance / 2, 0, 0}, narrow);
        SPHParticle right({k_distance / 2, 0, 0}, wide);
        left.setDensity(narrow.referenceDensity + k_densityOffset);
        right.setDensity(wide.referenceDensity + k_densityOffset);
        fluid.addParticle(left);
        fluid.addParticle(right);
        fluid.addParticle(SPHParticle({0.12, 0, 0}, narrow));
        fluid.initialize();

        const auto& particles = fluid.particles();
        requireNear(particles.host(0).pressure(),
                    narrow.soundSpeed * narrow.soundSpeed * k_densityOffset,
                    1.e-9,
                    "The narrower particle must use its own sound speed and reference density in the EOS.");
        requireNear(particles.host(1).pressure(),
                    wide.soundSpeed * wide.soundSpeed * k_densityOffset,
                    1.e-9,
                    "The wider particle must use its own sound speed and reference density in the EOS.");
        requireNear(
            particles.host(0).smoothingLength(), narrow.smoothingLength, 1.e-15, "The narrow h must survive setup.");
        requireNear(
            particles.host(1).smoothingLength(), wide.smoothingLength, 1.e-15, "The wide h must survive setup.");
        requireNear(particles.host(0).dynamicViscosity(),
                    narrow.dynamicViscosity,
                    1.e-15,
                    "The narrow particle's viscosity must survive setup.");
        requireNear(particles.host(1).dynamicViscosity(),
                    wide.dynamicViscosity,
                    1.e-15,
                    "The wide particle's viscosity must survive setup.");
        requireNear(particles.host(0).mass(),
                    narrow.referenceDensity * std::pow(narrow.spacing, 3),
                    1.e-14,
                    "Mass must use each particle's own reference volume and density.");
        requireNear(particles.host(1).mass(),
                    wide.referenceDensity * std::pow(wide.spacing, 3),
                    1.e-14,
                    "Mass must use each particle's own reference volume and density.");
        const Real impedanceLeft = narrow.referenceDensity * narrow.soundSpeed;
        const Real impedanceRight = wide.referenceDensity * wide.soundSpeed;
        // Each impedance is a product of positive fixture constants, so their sum is positive.
        const Real effectivePressure =
            (impedanceRight * particles.host(0).pressure() + impedanceLeft * particles.host(1).pressure()) /
            (impedanceLeft + impedanceRight);
        // Each density is its positive reference value plus densityOffset.
        const Real volumeLeft = particles.host(0).mass() / particles.host(0).density();
        const Real volumeRight = particles.host(1).mass() / particles.host(1).density();
        const Real expectedForce = 2 * volumeLeft * volumeRight * effectivePressure *
                                   computeReferenceWendlandRadialDerivative(k_distance, wide.smoothingLength);
        requireNear(particles.host(0).force().x,
                    expectedForce,
                    1.e-12 * std::abs(expectedForce),
                    "The initial pressure force must combine the two impedances and use the larger h.");
        requireNear(particles.host(1).force().x,
                    -expectedForce,
                    1.e-12 * std::abs(expectedForce),
                    "The other particle must receive the exact opposite initial pressure force.");

        fluid.step(k_smallStep);
        const auto& neighborhood = fluid.neighborhood();
        const auto& leftNeighbors = neighborhood.neighbors(0);
        const auto& rightNeighbors = neighborhood.neighbors(1);
        require(neighborhood.pairs().size() == 1 && leftNeighbors.size() == 1 && leftNeighbors[0] == 1 &&
                    rightNeighbors.size() == 1 && rightNeighbors[0] == 0 && neighborhood.neighbors(2).empty(),
                "The wider support must establish one reciprocal pair without reaching the isolated particle.");
        const auto& leftResult = particles.host(0);
        const auto& rightResult = particles.host(1);
        require(leftResult.velocity().x < -1.e-10 && rightResult.velocity().x > 1.e-10,
                "Positive pressures must produce a nonzero separating force within only the wider support.");
        const Vec3 leftMomentum = leftResult.mass() * leftResult.velocity();
        const Vec3 rightMomentum = rightResult.mass() * rightResult.velocity();
        requireNear(norm(leftMomentum + rightMomentum),
                    0,
                    1.e-12 * norm(leftMomentum) + 1.e-19,
                    "The pair must conserve linear momentum with unequal mass and support.");
        std::cout << "Mixed h pair: one physical pair, impulse magnitude " << norm(leftMomentum)
                  << " N s, momentum residual " << norm(leftMomentum + rightMomentum) << " N s.\n";
    }

    /// Owns the scalar reference state of one particle in the acoustic pair, independent of the solver storage.
    class AcousticParticleReferenceState
    {
    public:
        Real positionX; ///< Reference position along the pair axis [m].
        Real velocityX; ///< Reference velocity along the pair axis [m/s].
        Real density; ///< Reference trajectory's current mass density [kg/m³].
        Real densityRate{0}; ///< Density rate used by the next half-step [kg/(m³ s)].
    };

    /// Compares two acoustic steps with scalar reference updates on one fixed neighbor configuration.
    /// @param initialLeftVx Initial left particle velocity along the pair axis [m/s].
    /// @param initialRightVx Initial right particle velocity along the pair axis [m/s].
    /// @param separatesAfterKick Whether the pair must separate after the first pressure kick.
    /// @param checkCarriedTimeStep Whether to also verify the advection limit set by the carried force.
    void checkAcousticHalfSteps(Real initialLeftVx,
                                Real initialRightVx,
                                bool separatesAfterKick,
                                bool checkCarriedTimeStep = false)
    {
        SPHSolverCpu fluid;
        configureFluidSolver(fluid);
        constexpr Real k_carrierReferenceSpeed = 0.05;
        if (checkCarriedTimeStep)
        {
            fluid.setReferenceVelocity(k_carrierReferenceSpeed);
        }
        auto leftParameters = makeWaterParameters();
        leftParameters.referenceDensity = 980;
        leftParameters.soundSpeed = 24;
        auto rightParameters = makeWaterParameters();
        rightParameters.spacing = 0.02;
        rightParameters.smoothingLength = 0.026;
        rightParameters.referenceDensity = 1100;
        rightParameters.soundSpeed = 36;
        constexpr Real k_timeStep = 0.0001;
        constexpr Real k_halfStep = 0.5 * k_timeStep;
        AcousticParticleReferenceState left{-0.009, initialLeftVx, leftParameters.referenceDensity + 28};
        AcousticParticleReferenceState right{0.009, initialRightVx, rightParameters.referenceDensity + 7};
        SPHParticle first({left.positionX, 0, 0}, leftParameters);
        SPHParticle second({right.positionX, 0, 0}, rightParameters);
        first.setVelocity({left.velocityX, 0, 0});
        second.setVelocity({right.velocityX, 0, 0});
        first.setDensity(left.density);
        second.setDensity(right.density);
        fluid.addParticle(first);
        fluid.addParticle(second);
        fluid.initialize();
        require(fluid.timeStepLimits().advectionTimeStep > 2 * k_timeStep,
                "Both reference kicks must use one frozen advection configuration.");

        const Real derivative =
            computeReferenceWendlandRadialDerivative(right.positionX - left.positionX, rightParameters.smoothingLength);
        // The particles remain ordered on x for both short steps, with e_ij = -1 for the left particle.
        constexpr Real k_leftDirection = -1;
        const Real leftMass = first.mass();
        const Real rightMass = second.mass();
        // The fixture has positive mass and density, and the volumes stay frozen across the tested steps.
        const Real volumeLeft = leftMass / left.density;
        const Real volumeRight = rightMass / right.density;
        const Real volumeProduct = volumeLeft * volumeRight;
        const Real impedanceLeft = leftParameters.referenceDensity * leftParameters.soundSpeed;
        const Real impedanceRight = rightParameters.referenceDensity * rightParameters.soundSpeed;
        const Real impedanceSum = impedanceLeft + impedanceRight;
        // The fixture's densities and sound speeds make both the impedance sum and sum of squares positive.
        const Real inverseImpedanceSum = 1 / impedanceSum;
        const Real inverseImpedanceAverage =
            impedanceSum / (impedanceLeft * impedanceLeft + impedanceRight * impedanceRight);
        const Real averageImpedance = 2 * impedanceLeft * impedanceRight * inverseImpedanceSum;
        const Real inverseAverageSoundSpeed =
            0.5 * (leftParameters.referenceDensity + rightParameters.referenceDensity) * inverseImpedanceAverage;
        Real carriedForceOnLeft = 0;
        for (int kick = 0; kick < 2; ++kick)
        {
            left.positionX += k_halfStep * left.velocityX;
            right.positionX += k_halfStep * right.velocityX;
            left.density += k_halfStep * left.densityRate;
            right.density += k_halfStep * right.densityRate;
            const Real pressureLeft = leftParameters.soundSpeed * leftParameters.soundSpeed *
                                      (left.density - leftParameters.referenceDensity);
            const Real pressureRight = rightParameters.soundSpeed * rightParameters.soundSpeed *
                                       (right.density - rightParameters.referenceDensity);
            const Real averagePressure =
                inverseImpedanceSum * (pressureLeft * impedanceRight + pressureRight * impedanceLeft);
            const Real dissipativeVelocity = (pressureLeft - pressureRight) * inverseImpedanceAverage;
            const Real forceOnLeft =
                carriedForceOnLeft - 2 * averagePressure * volumeProduct * derivative * k_leftDirection;
            // Both fixture masses are positive and unchanged by either acoustic half.
            left.velocityX += k_timeStep * forceOnLeft / leftMass;
            right.velocityX -= k_timeStep * forceOnLeft / rightMass;
            left.positionX += k_halfStep * left.velocityX;
            right.positionX += k_halfStep * right.velocityX;

            const Real averageVelocity =
                inverseImpedanceSum * (impedanceLeft * left.velocityX + impedanceRight * right.velocityX);
            left.densityRate = left.density * derivative * volumeRight *
                               (dissipativeVelocity + 2 * (left.velocityX - averageVelocity) * k_leftDirection);
            right.densityRate = right.density * derivative * volumeLeft *
                                (-dissipativeVelocity - 2 * (right.velocityX - averageVelocity) * k_leftDirection);
            left.density += k_halfStep * left.densityRate;
            right.density += k_halfStep * right.densityRate;
            const Real velocityJump = (left.velocityX - right.velocityX) * k_leftDirection;
            const Real limiter = std::min(1.0, 3 * inverseAverageSoundSpeed * std::max(0.0, velocityJump));
            carriedForceOnLeft =
                averageImpedance * velocityJump * limiter * volumeProduct * derivative * k_leftDirection;
            if (kick == 0)
            {
                require((velocityJump > 0) == separatesAfterKick,
                        "The reference fixture must exercise the intended post-kick limiter branch.");
                require(separatesAfterKick ? carriedForceOnLeft > 1.e-8 : carriedForceOnLeft == 0,
                        "Post-kick separation must produce a measurable carried force, and approach must clear it.");
            }

            requireNear(
                fluid.step(k_timeStep), k_timeStep, 1.e-15, "The fixture needs the full specified acoustic step.");
            const auto& actualLeft = fluid.particles().host(0);
            const auto& actualRight = fluid.particles().host(1);
            requireNear(actualLeft.velocity().x,
                        left.velocityX,
                        1.e-11,
                        "The left carrier must enter the full kick one acoustic step after evaluation.");
            requireNear(actualRight.velocity().x,
                        right.velocityX,
                        1.e-11,
                        "The right carrier must enter its opposite full kick one acoustic step after evaluation.");
            requireNear(actualLeft.position().x,
                        left.positionX,
                        1.e-13,
                        "The left drifts must use the old and updated velocities.");
            requireNear(actualRight.position().x,
                        right.positionX,
                        1.e-13,
                        "The right drifts must use the old and updated velocities.");
            requireNear(actualLeft.densityRate(),
                        left.densityRate,
                        1.e-8,
                        "The left density rate must sum pressure jump and divergence.");
            requireNear(actualRight.densityRate(),
                        right.densityRate,
                        1.e-8,
                        "The right rate must use the reverse pressure jump.");
            requireNear(
                actualLeft.density(), left.density, 1.e-10, "The left density must use its carried and updated rates.");
            requireNear(actualRight.density(),
                        right.density,
                        1.e-10,
                        "The right density must use its carried and updated rates.");
            requireNear(actualLeft.pressure(),
                        leftParameters.soundSpeed * leftParameters.soundSpeed *
                            (left.density - leftParameters.referenceDensity),
                        1.e-6,
                        "The public left pressure must reflect the endpoint density.");
            requireNear(actualRight.pressure(),
                        rightParameters.soundSpeed * rightParameters.soundSpeed *
                            (right.density - rightParameters.referenceDensity),
                        1.e-6,
                        "The public right pressure must reflect the endpoint density.");
            if (checkCarriedTimeStep)
            {
                const Real hMin = leftParameters.smoothingLength;
                // The two unchanged positive masses receive equal and opposite carried forces.
                const Real acceleration = std::abs(carriedForceOnLeft) / std::min(leftMass, rightMass);
                const Real accelerationSpeed = 2 * std::sqrt(hMin * acceleration);
                const Real motionSpeed = std::max(std::abs(left.velocityX), std::abs(right.velocityX));
                require(accelerationSpeed > motionSpeed && accelerationSpeed > k_carrierReferenceSpeed,
                        "The separated fixture must make the carried pressure force control the advection limit.");
                const Real acousticSpeed = std::max({leftParameters.soundSpeed + std::abs(left.velocityX),
                                                     rightParameters.soundSpeed + std::abs(right.velocityX),
                                                     accelerationSpeed});
                // Acoustic speed is at least the fixture's positive sound speed, and the acceleration bound is active.
                checkPublishedTimeStepLimits(fluid, {0.6 * hMin / acousticSpeed, 0.25 * hMin / accelerationSpeed});
            }
        }
    }

    /// Checks persistent approach, persistent separation, and separation initiated by the first pressure kick.
    void checkAcousticOrdering()
    {
        // The first pressure kick reverses this weak approach, while the stronger approach remains closing.
        checkAcousticHalfSteps(0.003, -0.003, true);
        checkAcousticHalfSteps(0.40, -0.35, false);
        checkAcousticHalfSteps(-0.38, 0.20, true);
        checkAcousticHalfSteps(-0.38, 0.20, true, /*checkCarriedTimeStep=*/true);
        std::cout << "Mixed acoustic ordering: first kick, two density half steps and next-kick carrier agree.\n";
    }

    /// Advances a pair with equal and opposite tangential velocities and checks force and total momentum.
    /// Writes both outputs after the checks succeed.
    /// @param[out] tangentialSpeed Half the final relative tangential velocity [m/s].
    /// @param[out] kineticEnergyRatio Final kinetic energy divided by initial kinetic energy.
    /// @param leftViscosity Left particle dynamic viscosity [Pa·s].
    /// @param rightViscosity Right particle dynamic viscosity [Pa·s].
    void runTangentialPair(Real& tangentialSpeed, Real& kineticEnergyRatio, Real leftViscosity, Real rightViscosity)
    {
        SPHSolverCpu fluid;
        configureFluidSolver(fluid);
        auto leftParameters = makeWaterParameters();
        leftParameters.dynamicViscosity = leftViscosity;
        auto rightParameters = makeWaterParameters();
        rightParameters.dynamicViscosity = rightViscosity;
        constexpr Real k_speed = 0.25;
        constexpr Real k_distance = 0.015;
        // The fixed divisor 2 places the pair symmetrically about the origin.
        SPHParticle left({-k_distance / 2, 0, 0}, leftParameters);
        SPHParticle right({k_distance / 2, 0, 0}, rightParameters);
        left.setVelocity({0, k_speed, 0});
        right.setVelocity({0, -k_speed, 0});
        fluid.addParticle(left);
        fluid.addParticle(right);
        fluid.initialize();
        const Real viscositySum = leftViscosity + rightViscosity;
        const Real pairViscosity = viscositySum > 0 ? 2 * leftViscosity * rightViscosity / viscositySum : 0;
        const Real h = leftParameters.smoothingLength;
        const Real volume = left.referenceVolume();
        // The fixed separation of 0.015 m makes the regularized squared distance positive.
        const Real expectedForce = 4 * k_speed * pairViscosity * volume * volume * k_distance *
                                   computeReferenceWendlandRadialDerivative(k_distance, h) /
                                   (k_distance * k_distance + 0.01 * h * h);
        requireNear(fluid.particles().host(0).force().y,
                    expectedForce,
                    1.e-14 + 1.e-12 * std::abs(expectedForce),
                    "The initial tangential force should use the harmonic viscosity and the radial kernel derivative.");
        fluid.step(5.e-5);
        const auto& leftResult = fluid.particles().host(0);
        const auto& rightResult = fluid.particles().host(1);
        const Vec3 momentum = leftResult.mass() * leftResult.velocity() + rightResult.mass() * rightResult.velocity();
        requireNear(norm(momentum), 0, 1.e-14, "Tangential pair must preserve total linear momentum.");
        // Normalization uses the square of the fixed positive initial speed, 0.25 m/s.
        tangentialSpeed = 0.5 * (leftResult.velocity().y - rightResult.velocity().y);
        kineticEnergyRatio =
            0.5 * (normSquared(leftResult.velocity()) + normSquared(rightResult.velocity())) / (k_speed * k_speed);
    }

    /// Compares inviscid and viscous tangential motion and checks that viscosity dissipates kinetic energy.
    void checkViscosityDissipation()
    {
        Real inviscidSpeed;
        Real inviscidEnergyRatio;
        runTangentialPair(inviscidSpeed, inviscidEnergyRatio, 0, 0);
        Real viscousSpeed;
        Real viscousEnergyRatio;
        runTangentialPair(viscousSpeed, viscousEnergyRatio, 0.5, 3.5);
        requireNear(inviscidEnergyRatio,
                    1,
                    1.e-8,
                    "Zero viscosity and a tangential jump should preserve kinetic energy over the small step.");
        require(viscousSpeed > 0 && viscousSpeed < inviscidSpeed && viscousEnergyRatio < inviscidEnergyRatio - 1.e-5,
                "Nonzero viscosity should damp relative tangential motion and kinetic energy.");
        std::cout << "Tangential pair: inviscid and viscous kinetic energy ratios " << inviscidEnergyRatio << " and "
                  << viscousEnergyRatio << ".\n";
    }

    /// Tracks a small density pulse at two distances and checks symmetry and the order of arrival.
    void checkAcousticPropagation()
    {
        SPHSolverCpu fluid;
        configureFluidSolver(fluid);
        const auto parameters = makeWaterParameters();
        constexpr int k_halfLength = 12;
        constexpr int k_halfWidth = 4;
        constexpr int k_receiverOffset = 6;
        constexpr int k_farReceiverOffset = 9;
        constexpr Real k_densityAmplitude = 0.4;
        constexpr Real k_pulseHalfWidth = 0.025;
        std::size_t leftReceiverIndex = 0;
        std::size_t rightReceiverIndex = 0;
        std::size_t farReceiverIndex = 0;
        for (int z = -k_halfWidth; z <= k_halfWidth; ++z)
        {
            for (int y = -k_halfWidth; y <= k_halfWidth; ++y)
            {
                for (int x = -k_halfLength; x <= k_halfLength; ++x)
                {
                    const Vec3 point = parameters.spacing * Vec3{Real(x), Real(y), Real(z)};
                    SPHParticle particle(point, parameters);
                    if (std::abs(point.x) < k_pulseHalfWidth)
                    {
                        // The pulse half-width is the fixed positive length 0.025 m.
                        const Real profile = std::cos(0.5 * k_pi * point.x / k_pulseHalfWidth);
                        particle.setDensity(parameters.referenceDensity + k_densityAmplitude * profile * profile);
                    }
                    const auto index = fluid.addParticle(particle);
                    if (y == 0 && z == 0 && x == -k_receiverOffset)
                    {
                        leftReceiverIndex = index;
                    }
                    if (y == 0 && z == 0 && x == k_receiverOffset)
                    {
                        rightReceiverIndex = index;
                    }
                    if (y == 0 && z == 0 && x == k_farReceiverOffset)
                    {
                        farReceiverIndex = index;
                    }
                }
            }
        }
        fluid.initialize();
        const auto& particles = fluid.particles();
        requireNear(particles.host(rightReceiverIndex).pressure(),
                    0,
                    1.e-10,
                    "The remote pressure probe must start outside the seeded pulse.");

        constexpr Real k_arrivalThreshold = 0.005;
        constexpr int k_observations = 30;
        Real firstArrivalTime = 0;
        Real farArrivalTime = 0;
        Real peakDensityPerturbation = 0;
        Real symmetryResidual = 0;
        for (int sample = 1; sample <= k_observations; ++sample)
        {
            // makeWaterParameters() fixes the sound speed at 20 m/s for this fixture.
            const Real time = sample * (0.004 / parameters.soundSpeed);
            fluid.advanceTo(time);
            const Real rightSignal = particles.host(rightReceiverIndex).density() - parameters.referenceDensity;
            const Real leftSignal = particles.host(leftReceiverIndex).density() - parameters.referenceDensity;
            const Real farSignal = particles.host(farReceiverIndex).density() - parameters.referenceDensity;
            peakDensityPerturbation = std::max(peakDensityPerturbation, rightSignal);
            symmetryResidual = std::max(symmetryResidual, std::abs(rightSignal - leftSignal));
            if (firstArrivalTime == 0 && rightSignal >= k_arrivalThreshold)
            {
                firstArrivalTime = time;
            }
            if (farArrivalTime == 0 && farSignal >= k_arrivalThreshold)
            {
                farArrivalTime = time;
            }
        }
        require(peakDensityPerturbation > 2 * k_arrivalThreshold && peakDensityPerturbation < k_densityAmplitude,
                "A small compressive pulse must reach the remote probe without amplification above its initial peak.");
        require(firstArrivalTime > 0 && parameters.soundSpeed * firstArrivalTime <= 0.10,
                "The pressure signal should reach the remote probe on the acoustic time scale.");
        require(farArrivalTime > firstArrivalTime,
                "The farther receiver should cross the same pulse threshold after the nearer receiver.");
        requireNear(symmetryResidual, 0, 1.e-8, "The two symmetric pulse receivers should agree.");
        std::cout << "Acoustic pulse: response at " << k_receiverOffset * parameters.spacing << " and "
                  << k_farReceiverOffset * parameters.spacing << " m at t = " << firstArrivalTime << " and "
                  << farArrivalTime << " s, near-probe peak density perturbation " << peakDensityPerturbation
                  << " kg/m³.\n";
    }
} // namespace

/// Runs the standalone CPU SPH checks and returns a nonzero status on failure.
int main()
{
    try
    {
        checkUniformStationaryLattice();
        checkUniformGravity();
        checkGlobalAcousticLimit();
        checkTimeStepLimitsAcrossAdvection();
        checkAsymmetricSupportAndPressure();
        checkAcousticOrdering();
        checkViscosityDissipation();
        checkAcousticPropagation();
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Stage 1 CPU SPH: " << error.what() << '\n';
        return 1;
    }
}
