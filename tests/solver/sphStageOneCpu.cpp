/// @file sphStageOneCpu.cpp
#include "solver/SPHSolver.h"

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

    void configure(SPHSolver& fluid, const Vec3& gravity = {})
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
        SPHSolver fluid;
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
        SPHSolver fluid;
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

    void checkPerParticleAcousticLimit()
    {
        SPHSolver fluid;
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

        constexpr Real expectedAcousticLimit = 0.000195;
        const auto limits = fluid.timeStepLimits();
        requireNear(limits.acoustic, expectedAcousticLimit, 1.e-15,
                    "Acoustic CFL must reduce h_i/(c_i + |v_i|), with the two properties kept on the same particle.");
        require(limits.advection > limits.acoustic, "The separated fixture should be limited by acoustics.");
        requireNear(fluid.step(0.01), expectedAcousticLimit, 1.e-15,
                    "The accepted step must obey the more restrictive particle's acoustic limit.");
        std::cout << "Mixed h and c acoustic limit: " << fluid.time() << " s.\n";
    }

    void checkAsymmetricSupportAndPressure()
    {
        SPHSolver fluid;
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

    class TangentialResult
    {
    public:
        Real speed;
        Real kineticEnergyRatio;
    };

    TangentialResult runTangentialPair(Real leftViscosity, Real rightViscosity)
    {
        SPHSolver fluid;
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
        SPHSolver fluid;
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
        checkPerParticleAcousticLimit();
        checkAsymmetricSupportAndPressure();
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
