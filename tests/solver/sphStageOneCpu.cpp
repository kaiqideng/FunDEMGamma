/// @file sphStageOneCpu.cpp
#include "solver/SPHSolverCpu.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace
{
    using namespace fundem;

    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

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

    SPHParameters water()
    {
        SPHParameters parameters;
        parameters.spacing = 0.01;
        parameters.smoothingLength = 0.013;
        parameters.referenceDensity = 1000;
        parameters.soundSpeed = 20;
        parameters.dynamicViscosity = 0;
        return parameters;
    }

    void configure(SPHSolverCpu& fluid, const Vec3& gravity = {})
    {
        fluid.setDomain({-0.25, -0.25, -0.25}, {0.25, 0.25, 0.25});
        fluid.setGravity(gravity);
        fluid.setReferenceVelocity(1);
    }

    Real wendlandRadialDerivative(Real distance, Real h)
    {
        // The callers supply h = 0.013 or 0.026 m, and both h^4 and the factors 2, 16 and pi are positive.
        const Real q = distance / h;
        return -105 * q * std::pow(1 - q / 2, 3) / (16 * k_pi * std::pow(h, 4));
    }

    void checkUniformStationaryLattice()
    {
        SPHSolverCpu fluid;
        configure(fluid);
        const auto parameters = water();
        constexpr int halfWidth = 3;
        std::size_t center = 0;
        std::size_t edge = 0;
        for (int z = -halfWidth; z <= halfWidth; ++z)
        {
            for (int y = -halfWidth; y <= halfWidth; ++y)
            {
                for (int x = -halfWidth; x <= halfWidth; ++x)
                {
                    const Vec3 point = parameters.spacing * Vec3{Real(x), Real(y), Real(z)};
                    const auto index = fluid.addParticle(SPHParticle(point, parameters));
                    if (x == 0 && y == 0 && z == 0)
                    {
                        center = index;
                    }
                    if (x == halfWidth && y == 0 && z == 0)
                    {
                        edge = index;
                    }
                }
            }
        }
        fluid.initialize();
        fluid.advanceTo(0.0004);
        const auto& particles = fluid.particles();
        requireNear(norm(particles.host(center).kernelGradientSum()), 0, 1.e-10,
                    "The central complete lattice stencil should cancel its kernel gradients.");
        require(norm(particles.host(edge).kernelGradientSum()) > 1,
                "The finite lattice edge should have a nonzero kernel gradient sum.");
        Real maximumSpeed = 0;
        Real maximumPressure = 0;
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            const auto& particle = particles.host(i);
            maximumSpeed = std::max(maximumSpeed, norm(particle.velocity()));
            maximumPressure = std::max(maximumPressure, std::abs(particle.pressure()));
            requireNear(particle.density(), parameters.referenceDensity, 1.e-10,
                        "A static zero-pressure lattice should preserve reference density.");
            requireNear(fluid.densitySummation().at(i), parameters.referenceDensity, 1.e-10,
                        "Normalized density summation should return reference density even on a truncated stencil.");
        }
        requireNear(maximumSpeed, 0, 1.e-12, "A finite zero-pressure lattice should be at rest without gravity.");
        requireNear(maximumPressure, 0, 1.e-8, "The free surface should retain zero gauge pressure.");
        std::cout << "Stationary finite lattice: " << particles.size() << " particles, maximum speed "
                  << maximumSpeed << " m/s.\n";
    }

    void checkUniformGravity()
    {
        SPHSolverCpu fluid;
        const Vec3 gravity{1.2, -2.1, -9.81};
        configure(fluid, gravity);
        const auto parameters = water();
        const Vec3 position{0.02, -0.03, 0.08};
        const Vec3 velocity{0.11, -0.07, 0.04};
        SPHParticle particle(position, parameters);
        particle.setVelocity(velocity);
        fluid.addParticle(particle);
        fluid.initialize();

        constexpr Real firstStep = 0.00005;
        requireNear(fluid.step(firstStep), firstStep, 1.e-15, "The step should respect the requested duration.");
        requireNear(fluid.time(), firstStep, 1.e-15, "The clock must advance by the accepted step.");
        constexpr Real target = 0.00137;
        fluid.advanceTo(target);
        const auto& result = fluid.particles().host(0);
        const Vec3 expectedPosition = position + velocity * target + (0.5 * target * target) * gravity;
        const Vec3 expectedVelocity = velocity + target * gravity;
        requireNear(fluid.time(), target, 1.e-14, "An acoustic substep must reach the requested target exactly.");
        requireNear(norm(result.position() - expectedPosition), 0, 1.e-12, "Gravity displacement should be quadratic.");
        requireNear(norm(result.velocity() - expectedVelocity), 0, 1.e-12, "Gravity velocity should be linear in time.");
        requireNear(result.density(), parameters.referenceDensity, 1.e-10,
                    "A lone particle should have no density change during free fall.");
        std::cout << "Gravity: velocity and position agree with the analytical trajectory at t = "
                  << fluid.time() << " s.\n";
    }

    void checkGlobalAcousticLimit()
    {
        SPHSolverCpu fluid;
        configure(fluid);
        auto narrow = water();
        narrow.smoothingLength = 0.013;
        narrow.soundSpeed = 10;
        auto wide = water();
        wide.smoothingLength = 0.026;
        wide.soundSpeed = 80;
        fluid.addParticle(SPHParticle({-0.10, 0, 0}, narrow));
        fluid.addParticle(SPHParticle({0.10, 0, 0}, wide));
        fluid.initialize();

        constexpr Real expectedAcousticLimit = 0.0000975;
        const auto limits = fluid.timeStepLimits();
        requireNear(limits.acoustic, expectedAcousticLimit, 1.e-15,
                    "Acoustic CFL must combine the smallest h and the largest signal speed across the fluid.");
        require(limits.advection > limits.acoustic, "The separated fixture should be limited by acoustics.");
        requireNear(fluid.step(0.01), expectedAcousticLimit, 1.e-15,
                    "The accepted step must obey the global acoustic limit.");
        std::cout << "Mixed h and c acoustic limit: " << fluid.time() << " s.\n";
    }

    void checkPublishedTimeStepLimits(const SPHSolverCpu& fluid, const SPHSolverCpu::TimeStepLimits& expected)
    {
        const Real time = fluid.time();
        for (int query = 0; query < 2; ++query)
        {
            const auto actual = fluid.timeStepLimits();
            requireNear(actual.acoustic, expected.acoustic, 1.e-15,
                        "The acoustic limit must reflect the current published state.");
            requireNear(actual.advection, expected.advection, 1.e-15,
                        "The advection limit must reflect the current published state.");
            requireNear(fluid.time(), time, 0, "Reading the time-step limits must not change the clock.");
        }
    }

    void checkTimeStepLimitsAcrossAdvection()
    {
        constexpr Real gravityX = 100;
        constexpr Real firstInitialSpeed = 2.90;
        constexpr Real secondInitialSpeed = 2.40;
        SPHSolverCpu fluid;
        configure(fluid, {gravityX, 0, 0});
        auto narrow = water();
        auto wide = water();
        wide.spacing = 0.02;
        wide.smoothingLength = 0.026;
        wide.soundSpeed = 36;
        wide.dynamicViscosity = 39;
        SPHParticle first({-0.10, 0, 0}, narrow);
        SPHParticle second({0.10, 0, 0}, wide);
        first.setVelocity({firstInitialSpeed, 0, 0});
        second.setVelocity({secondInitialSpeed, 0, 0});
        fluid.addParticle(first);
        fluid.addParticle(second);
        fluid.initialize();

        const Real hMin = narrow.smoothingLength;
        // The two fixed h values and reference densities are positive; the wider particle supplies the maximum viscosity.
        const Real viscousSpeed = wide.dynamicViscosity / (wide.referenceDensity * hMin);
        const Real accelerationSpeed = 2 * std::sqrt(hMin * gravityX);
        const auto checkCompletedState = [&]()
        {
            const auto& particles = fluid.particles();
            const Real firstSpeed = norm(particles.host(0).velocity());
            const Real secondSpeed = norm(particles.host(1).velocity());
            requireNear(firstSpeed, firstInitialSpeed + gravityX * fluid.time(), 1.e-12,
                        "The first clock fixture particle must remain in isolated free fall.");
            requireNear(secondSpeed, secondInitialSpeed + gravityX * fluid.time(), 1.e-12,
                        "The second clock fixture particle must remain in isolated free fall.");
            const Real acousticSpeed = std::max({narrow.soundSpeed + firstSpeed, wide.soundSpeed + secondSpeed,
                                                accelerationSpeed});
            const Real advectionSpeed = std::max({Real{1}, firstSpeed, secondSpeed, accelerationSpeed, viscousSpeed});
            // Acoustic speed is at least a positive sound speed; the reference speed keeps advection speed positive.
            const SPHSolverCpu::TimeStepLimits expected{0.6 * hMin / acousticSpeed, 0.25 * hMin / advectionSpeed};
            checkPublishedTimeStepLimits(fluid, expected);
            return expected;
        };

        const Real initialBudget = checkCompletedState().advection;
        requireNear(initialBudget, 0.0010833333333333333, 1.e-15,
                    "The initial advection budget must use the global viscous restriction.");
        constexpr Real clippedStep = 0.00005;
        requireNear(fluid.step(clippedStep), clippedStep, 1.e-15,
                    "A requested step can end before the acoustic or advection limit.");
        for (int step = 0; step < 8 && fluid.time() < initialBudget - 1.e-15; ++step)
        {
            const auto limits = checkCompletedState();
            const Real remainder = initialBudget - fluid.time();
            requireNear(fluid.step(0.01), std::min(limits.acoustic, remainder), 1.e-15,
                        "The step must use current acoustics and respect the original advection boundary.");
        }
        requireNear(fluid.time(), initialBudget, 1.e-15, "The old advection interval must end at its original budget.");
        const auto refreshed = checkCompletedState();
        require(refreshed.advection < initialBudget,
                "The accelerated narrower particle should overtake the initial viscosity restriction.");
        requireNear(fluid.step(0.01), std::min(refreshed.acoustic, refreshed.advection), 1.e-15,
                    "A step after the boundary must schedule a fresh advection interval.");
        checkCompletedState();
        std::cout << "Time-step limits: initial viscosity budget " << initialBudget << " s, velocity-limited refresh "
                  << refreshed.advection << " s.\n";
    }

    void checkAsymmetricSupportAndPressure()
    {
        SPHSolverCpu fluid;
        configure(fluid);
        auto narrow = water();
        narrow.referenceDensity = 980;
        narrow.soundSpeed = 24;
        narrow.dynamicViscosity = 0.002;
        auto wide = water();
        wide.spacing = 0.02;
        wide.smoothingLength = 0.026;
        wide.referenceDensity = 1100;
        wide.soundSpeed = 36;
        wide.dynamicViscosity = 0.017;
        constexpr Real distance = 0.04;
        constexpr Real densityOffset = 0.25;
        constexpr Real smallStep = 1.e-6;
        // The fixed divisor 2 places the pair symmetrically about the origin.
        SPHParticle left({-distance / 2, 0, 0}, narrow);
        SPHParticle right({distance / 2, 0, 0}, wide);
        left.setDensity(narrow.referenceDensity + densityOffset);
        right.setDensity(wide.referenceDensity + densityOffset);
        fluid.addParticle(left);
        fluid.addParticle(right);
        fluid.addParticle(SPHParticle({0.12, 0, 0}, narrow));
        fluid.initialize();

        const auto& particles = fluid.particles();
        requireNear(particles.host(0).pressure(), narrow.soundSpeed * narrow.soundSpeed * densityOffset, 1.e-9,
                    "The narrower particle must use its own sound speed and reference density in the EOS.");
        requireNear(particles.host(1).pressure(), wide.soundSpeed * wide.soundSpeed * densityOffset, 1.e-9,
                    "The wider particle must use its own sound speed and reference density in the EOS.");
        requireNear(particles.host(0).smoothingLength(), narrow.smoothingLength, 1.e-15, "The narrow h must survive setup.");
        requireNear(particles.host(1).smoothingLength(), wide.smoothingLength, 1.e-15, "The wide h must survive setup.");
        requireNear(particles.host(0).dynamicViscosity(), narrow.dynamicViscosity, 1.e-15,
                    "The narrow particle's viscosity must survive setup.");
        requireNear(particles.host(1).dynamicViscosity(), wide.dynamicViscosity, 1.e-15,
                    "The wide particle's viscosity must survive setup.");
        requireNear(particles.host(0).mass(), narrow.referenceDensity * std::pow(narrow.spacing, 3), 1.e-14,
                    "Mass must use each particle's own reference volume and density.");
        requireNear(particles.host(1).mass(), wide.referenceDensity * std::pow(wide.spacing, 3), 1.e-14,
                    "Mass must use each particle's own reference volume and density.");
        const Real impedanceLeft = narrow.referenceDensity * narrow.soundSpeed;
        const Real impedanceRight = wide.referenceDensity * wide.soundSpeed;
        // Each impedance is a product of positive fixture constants, so their sum is positive.
        const Real effectivePressure = (impedanceRight * particles.host(0).pressure() +
            impedanceLeft * particles.host(1).pressure()) / (impedanceLeft + impedanceRight);
        // Each density is its positive reference value plus densityOffset.
        const Real volumeLeft = particles.host(0).mass() / particles.host(0).density();
        const Real volumeRight = particles.host(1).mass() / particles.host(1).density();
        const Real expectedForce = 2 * volumeLeft * volumeRight * effectivePressure *
            wendlandRadialDerivative(distance, wide.smoothingLength);
        requireNear(particles.host(0).force().x, expectedForce, 1.e-12 * std::abs(expectedForce),
                    "The initial pressure force must combine the two impedances and use the larger h.");
        requireNear(particles.host(1).force().x, -expectedForce, 1.e-12 * std::abs(expectedForce),
                    "The other particle must receive the exact opposite initial pressure force.");

        fluid.step(smallStep);
        const auto& neighborhood = fluid.neighborhood();
        const auto& neighborsLeft = neighborhood.neighbors(0);
        const auto& neighborsRight = neighborhood.neighbors(1);
        require(neighborhood.pairs().size() == 1 && neighborsLeft.size() == 1 && neighborsLeft[0] == 1 &&
                    neighborsRight.size() == 1 && neighborsRight[0] == 0 && neighborhood.neighbors(2).empty(),
                "The wider support must establish one reciprocal pair without reaching the isolated particle.");
        const auto& leftResult = particles.host(0);
        const auto& rightResult = particles.host(1);
        require(leftResult.velocity().x < -1.e-10 && rightResult.velocity().x > 1.e-10,
                "Positive pressures must produce a nonzero separating force within only the wider support.");
        const Vec3 pLeft = leftResult.mass() * leftResult.velocity();
        const Vec3 pRight = rightResult.mass() * rightResult.velocity();
        requireNear(norm(pLeft + pRight), 0, 1.e-12 * norm(pLeft) + 1.e-19,
                    "The pair must conserve linear momentum with unequal mass and support.");
        std::cout << "Mixed h pair: one physical pair, impulse magnitude " << norm(pLeft)
                  << " N s, momentum residual " << norm(pLeft + pRight) << " N s.\n";
    }

    class AcousticPointReference
    {
    public:
        Real x;
        Real vx;
        Real density;
        Real densityRate{0};
    };

    void checkAcousticHalfSteps(
        Real initialLeftVx, Real initialRightVx, bool separatesAfterKick, bool checkCarriedTimeStep = false)
    {
        SPHSolverCpu fluid;
        configure(fluid);
        constexpr Real carrierReferenceSpeed = 0.05;
        if (checkCarriedTimeStep)
        {
            fluid.setReferenceVelocity(carrierReferenceSpeed);
        }
        auto leftParameters = water();
        leftParameters.referenceDensity = 980;
        leftParameters.soundSpeed = 24;
        auto rightParameters = water();
        rightParameters.spacing = 0.02;
        rightParameters.smoothingLength = 0.026;
        rightParameters.referenceDensity = 1100;
        rightParameters.soundSpeed = 36;
        constexpr Real timeStep = 0.0001;
        constexpr Real halfStep = 0.5 * timeStep;
        AcousticPointReference left{-0.009, initialLeftVx, leftParameters.referenceDensity + 28};
        AcousticPointReference right{0.009, initialRightVx, rightParameters.referenceDensity + 7};
        SPHParticle first({left.x, 0, 0}, leftParameters);
        SPHParticle second({right.x, 0, 0}, rightParameters);
        first.setVelocity({left.vx, 0, 0});
        second.setVelocity({right.vx, 0, 0});
        first.setDensity(left.density);
        second.setDensity(right.density);
        fluid.addParticle(first);
        fluid.addParticle(second);
        fluid.initialize();
        require(fluid.timeStepLimits().advection > 2 * timeStep,
                "Both reference kicks must use one frozen advection configuration.");

        const Real derivative = wendlandRadialDerivative(right.x - left.x, rightParameters.smoothingLength);
        // The particles remain ordered on x for both short steps, with e_ij = -1 for the left particle.
        constexpr Real leftDirection = -1;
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
        const Real inverseImpedanceAverage = impedanceSum /
            (impedanceLeft * impedanceLeft + impedanceRight * impedanceRight);
        const Real averageImpedance = 2 * impedanceLeft * impedanceRight * inverseImpedanceSum;
        const Real inverseAverageSoundSpeed = 0.5 * (leftParameters.referenceDensity + rightParameters.referenceDensity) *
            inverseImpedanceAverage;
        Real carriedForceOnLeft = 0;
        for (int kick = 0; kick < 2; ++kick)
        {
            left.x += halfStep * left.vx;
            right.x += halfStep * right.vx;
            left.density += halfStep * left.densityRate;
            right.density += halfStep * right.densityRate;
            const Real pressureLeft = leftParameters.soundSpeed * leftParameters.soundSpeed *
                (left.density - leftParameters.referenceDensity);
            const Real pressureRight = rightParameters.soundSpeed * rightParameters.soundSpeed *
                (right.density - rightParameters.referenceDensity);
            const Real averagePressure = inverseImpedanceSum *
                (pressureLeft * impedanceRight + pressureRight * impedanceLeft);
            const Real dissipativeVelocity = (pressureLeft - pressureRight) * inverseImpedanceAverage;
            const Real forceOnLeft = carriedForceOnLeft -
                2 * averagePressure * volumeProduct * derivative * leftDirection;
            // Both fixture masses are positive and unchanged by either acoustic half.
            left.vx += timeStep * forceOnLeft / leftMass;
            right.vx -= timeStep * forceOnLeft / rightMass;
            left.x += halfStep * left.vx;
            right.x += halfStep * right.vx;

            const Real averageVelocity = inverseImpedanceSum *
                (impedanceLeft * left.vx + impedanceRight * right.vx);
            left.densityRate = left.density * derivative * volumeRight *
                (dissipativeVelocity + 2 * (left.vx - averageVelocity) * leftDirection);
            right.densityRate = right.density * derivative * volumeLeft *
                (-dissipativeVelocity - 2 * (right.vx - averageVelocity) * leftDirection);
            left.density += halfStep * left.densityRate;
            right.density += halfStep * right.densityRate;
            const Real velocityJump = (left.vx - right.vx) * leftDirection;
            const Real limiter = std::min(1.0, 3 * inverseAverageSoundSpeed * std::max(0.0, velocityJump));
            carriedForceOnLeft = averageImpedance * velocityJump * limiter * volumeProduct *
                derivative * leftDirection;
            if (kick == 0)
            {
                require((velocityJump > 0) == separatesAfterKick,
                        "The reference fixture must exercise the intended post-kick limiter branch.");
                require(separatesAfterKick ? carriedForceOnLeft > 1.e-8 : carriedForceOnLeft == 0,
                        "Post-kick separation must produce a measurable carried force, and approach must clear it.");
            }

            requireNear(fluid.step(timeStep), timeStep, 1.e-15, "The fixture needs the full specified acoustic step.");
            const auto& actualLeft = fluid.particles().host(0);
            const auto& actualRight = fluid.particles().host(1);
            requireNear(actualLeft.velocity().x, left.vx, 1.e-11,
                        "The left carrier must enter the full kick one acoustic step after evaluation.");
            requireNear(actualRight.velocity().x, right.vx, 1.e-11,
                        "The right carrier must enter its opposite full kick one acoustic step after evaluation.");
            requireNear(actualLeft.position().x, left.x, 1.e-13,
                        "The left drifts must use the old and updated velocities.");
            requireNear(actualRight.position().x, right.x, 1.e-13,
                        "The right drifts must use the old and updated velocities.");
            requireNear(actualLeft.densityRate(), left.densityRate, 1.e-8,
                        "The left density rate must sum pressure jump and divergence.");
            requireNear(actualRight.densityRate(), right.densityRate, 1.e-8,
                        "The right rate must use the reverse pressure jump.");
            requireNear(actualLeft.density(), left.density, 1.e-10,
                        "The left density must use its carried and updated rates.");
            requireNear(actualRight.density(), right.density, 1.e-10,
                        "The right density must use its carried and updated rates.");
            requireNear(actualLeft.pressure(), leftParameters.soundSpeed * leftParameters.soundSpeed *
                        (left.density - leftParameters.referenceDensity), 1.e-6,
                        "The public left pressure must reflect the endpoint density.");
            requireNear(actualRight.pressure(), rightParameters.soundSpeed * rightParameters.soundSpeed *
                        (right.density - rightParameters.referenceDensity), 1.e-6,
                        "The public right pressure must reflect the endpoint density.");
            if (checkCarriedTimeStep)
            {
                const Real hMin = leftParameters.smoothingLength;
                // The two unchanged positive masses receive equal and opposite carried forces.
                const Real acceleration = std::abs(carriedForceOnLeft) / std::min(leftMass, rightMass);
                const Real accelerationSpeed = 2 * std::sqrt(hMin * acceleration);
                const Real motionSpeed = std::max(std::abs(left.vx), std::abs(right.vx));
                require(accelerationSpeed > motionSpeed && accelerationSpeed > carrierReferenceSpeed,
                        "The separated fixture must make the carried pressure force control the advection limit.");
                const Real acousticSpeed = std::max({leftParameters.soundSpeed + std::abs(left.vx),
                    rightParameters.soundSpeed + std::abs(right.vx), accelerationSpeed});
                // Acoustic speed is at least the fixture's positive sound speed, and the acceleration bound is active.
                checkPublishedTimeStepLimits(fluid, {0.6 * hMin / acousticSpeed, 0.25 * hMin / accelerationSpeed});
            }
        }
    }

    void checkAcousticOrdering()
    {
        // The first pressure kick reverses this weak approach, while the stronger approach remains closing.
        checkAcousticHalfSteps(0.003, -0.003, true);
        checkAcousticHalfSteps(0.40, -0.35, false);
        checkAcousticHalfSteps(-0.38, 0.20, true);
        checkAcousticHalfSteps(-0.38, 0.20, true, /*checkCarriedTimeStep=*/true);
        std::cout << "Mixed acoustic ordering: first kick, two density half steps and next-kick carrier agree.\n";
    }

    class TangentialResult
    {
    public:
        Real speed;
        Real kineticEnergyRatio;
    };

    TangentialResult runTangentialPair(Real leftViscosity, Real rightViscosity)
    {
        SPHSolverCpu fluid;
        configure(fluid);
        auto leftParameters = water();
        leftParameters.dynamicViscosity = leftViscosity;
        auto rightParameters = water();
        rightParameters.dynamicViscosity = rightViscosity;
        constexpr Real speed = 0.25;
        constexpr Real distance = 0.015;
        // The fixed divisor 2 places the pair symmetrically about the origin.
        SPHParticle left({-distance / 2, 0, 0}, leftParameters);
        SPHParticle right({distance / 2, 0, 0}, rightParameters);
        left.setVelocity({0, speed, 0});
        right.setVelocity({0, -speed, 0});
        fluid.addParticle(left);
        fluid.addParticle(right);
        fluid.initialize();
        const Real viscositySum = leftViscosity + rightViscosity;
        const Real pairViscosity = viscositySum > 0 ? 2 * leftViscosity * rightViscosity / viscositySum : 0;
        const Real h = leftParameters.smoothingLength;
        const Real volume = left.referenceVolume();
        // The fixed separation of 0.015 m makes the regularized squared distance positive.
        const Real expectedForce = 4 * speed * pairViscosity * volume * volume * distance *
            wendlandRadialDerivative(distance, h) / (distance * distance + 0.01 * h * h);
        requireNear(fluid.particles().host(0).force().y, expectedForce, 1.e-14 + 1.e-12 * std::abs(expectedForce),
                    "The initial tangential force should use the harmonic viscosity and the radial kernel derivative.");
        fluid.step(5.e-5);
        const auto& leftResult = fluid.particles().host(0);
        const auto& rightResult = fluid.particles().host(1);
        const Vec3 momentum = leftResult.mass() * leftResult.velocity() + rightResult.mass() * rightResult.velocity();
        requireNear(norm(momentum), 0, 1.e-14, "Tangential pair must preserve total linear momentum.");
        // Normalization uses the square of the fixed positive initial speed, 0.25 m/s.
        return {0.5 * (leftResult.velocity().y - rightResult.velocity().y),
                0.5 * (normSquared(leftResult.velocity()) + normSquared(rightResult.velocity())) / (speed * speed)};
    }

    void checkViscosityDissipation()
    {
        const auto inviscid = runTangentialPair(0, 0);
        const auto viscous = runTangentialPair(0.5, 3.5);
        requireNear(inviscid.kineticEnergyRatio, 1, 1.e-8,
                    "Zero viscosity and a tangential jump should preserve kinetic energy over the small step.");
        require(viscous.speed > 0 && viscous.speed < inviscid.speed &&
                    viscous.kineticEnergyRatio < inviscid.kineticEnergyRatio - 1.e-5,
                "Nonzero viscosity should damp relative tangential motion and kinetic energy.");
        std::cout << "Tangential pair: inviscid and viscous kinetic energy ratios "
                  << inviscid.kineticEnergyRatio << " and " << viscous.kineticEnergyRatio << ".\n";
    }

    void checkAcousticPropagation()
    {
        SPHSolverCpu fluid;
        configure(fluid);
        const auto parameters = water();
        constexpr int halfLength = 12;
        constexpr int halfWidth = 4;
        constexpr int receiverOffset = 6;
        constexpr int farReceiverOffset = 9;
        constexpr Real densityAmplitude = 0.4;
        constexpr Real pulseHalfWidth = 0.025;
        std::size_t receiverLeft = 0;
        std::size_t receiverRight = 0;
        std::size_t receiverFar = 0;
        for (int z = -halfWidth; z <= halfWidth; ++z)
        {
            for (int y = -halfWidth; y <= halfWidth; ++y)
            {
                for (int x = -halfLength; x <= halfLength; ++x)
                {
                    const Vec3 point = parameters.spacing * Vec3{Real(x), Real(y), Real(z)};
                    SPHParticle particle(point, parameters);
                    if (std::abs(point.x) < pulseHalfWidth)
                    {
                        // The pulse half-width is the fixed positive length 0.025 m.
                        const Real profile = std::cos(0.5 * k_pi * point.x / pulseHalfWidth);
                        particle.setDensity(parameters.referenceDensity + densityAmplitude * profile * profile);
                    }
                    const auto index = fluid.addParticle(particle);
                    if (y == 0 && z == 0 && x == -receiverOffset)
                    {
                        receiverLeft = index;
                    }
                    if (y == 0 && z == 0 && x == receiverOffset)
                    {
                        receiverRight = index;
                    }
                    if (y == 0 && z == 0 && x == farReceiverOffset)
                    {
                        receiverFar = index;
                    }
                }
            }
        }
        fluid.initialize();
        const auto& particles = fluid.particles();
        requireNear(particles.host(receiverRight).pressure(), 0, 1.e-10,
                    "The remote pressure probe must start outside the seeded pulse.");

        constexpr Real arrivalThreshold = 0.005;
        constexpr int observations = 30;
        Real firstArrival = 0;
        Real farArrival = 0;
        Real peak = 0;
        Real symmetryResidual = 0;
        for (int sample = 1; sample <= observations; ++sample)
        {
            // water() fixes the sound speed at 20 m/s for this fixture.
            const Real time = sample * (0.004 / parameters.soundSpeed);
            fluid.advanceTo(time);
            const Real rightSignal = particles.host(receiverRight).density() - parameters.referenceDensity;
            const Real leftSignal = particles.host(receiverLeft).density() - parameters.referenceDensity;
            const Real farSignal = particles.host(receiverFar).density() - parameters.referenceDensity;
            peak = std::max(peak, rightSignal);
            symmetryResidual = std::max(symmetryResidual, std::abs(rightSignal - leftSignal));
            if (firstArrival == 0 && rightSignal >= arrivalThreshold)
            {
                firstArrival = time;
            }
            if (farArrival == 0 && farSignal >= arrivalThreshold)
            {
                farArrival = time;
            }
        }
        require(peak > 2 * arrivalThreshold && peak < densityAmplitude,
                "A small compressive pulse must reach the remote probe without amplification above its initial peak.");
        require(firstArrival > 0 && parameters.soundSpeed * firstArrival <= 0.10,
                "The pressure signal should reach the remote probe on the acoustic time scale.");
        require(farArrival > firstArrival,
                "The farther receiver should cross the same pulse threshold after the nearer receiver.");
        requireNear(symmetryResidual, 0, 1.e-8, "The two symmetric pulse receivers should agree.");
        std::cout << "Acoustic pulse: response at " << receiverOffset * parameters.spacing << " and "
                  << farReceiverOffset * parameters.spacing << " m at t = " << firstArrival << " and "
                  << farArrival << " s, near-probe peak density perturbation " << peak << " kg/m³.\n";
    }
} // namespace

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
