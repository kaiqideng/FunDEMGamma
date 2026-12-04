/// @file MotionIntegrationCases.h
#pragma once

#include "execution/sharedCore/motionFunction.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "particle/types/LevelSetParticle.h"
#include "particle/types/Sphere.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace fundem::test
{
    enum class MotionStage
    {
        Velocity, Pose
    };

    template <class t_particle>
    void applyHostMotionStage(t_particle& particle, const Vec3& gravity, MotionStage stage, Real timeStep)
    {
        if (stage == MotionStage::Velocity)
        {
            integrateLinearVelocity(particle.*PointMass::k_velocityMember, particle.force(), gravity,
                                    particle.inverseMass(), timeStep);
            if constexpr (std::is_base_of_v<RigidBody, t_particle>)
            {
                integrateAngularVelocity(particle.*RigidBody::k_angularVelocityMember, particle.torque(),
                                         particle.orientation(), particle.inertiaTensor(), particle.inverseInertiaTensor(),
                                         timeStep);
            }
        }
        else
        {
            integratePosition(particle.*PointMass::k_positionMember, particle.velocity(), timeStep);
            if constexpr (std::is_base_of_v<RigidBody, t_particle>)
            {
                integrateOrientation(
                    particle.*RigidBody::k_orientationMember, particle.*RigidBody::k_angularVelocityMember,
                    particle.inertiaTensor(), particle.inverseInertiaTensor(), timeStep);
            }
        }
    }

    inline void requireMotion(bool condition, const char* label)
    {
        if (!condition)
        {
            std::fprintf(stderr, "%s\n", label);
            std::exit(EXIT_FAILURE);
        }
    }

    inline void checkMotion(Real actual, Real expected, const char* label)
    {
        if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-12 * (1 + std::abs(expected)))
        {
            std::fprintf(stderr, "%s: expected %.17g, got %.17g\n", label, expected, actual);
            std::exit(EXIT_FAILURE);
        }
    }

    inline void checkMotion(const Vec3& actual, const Vec3& expected, const char* label)
    {
        checkMotion(actual.x, expected.x, label);
        checkMotion(actual.y, expected.y, label);
        checkMotion(actual.z, expected.z, label);
    }

    inline void checkMotion(const Quaternion& actual, const Quaternion& expected, const char* label)
    {
        const Quaternion aligned = dot(actual, expected) < 0 ? -actual : actual;
        checkMotion(aligned.w, expected.w, label);
        checkMotion(aligned.x, expected.x, label);
        checkMotion(aligned.y, expected.y, label);
        checkMotion(aligned.z, expected.z, label);
    }

    template <class t_motionStep>
    void checkPointMassMotion(const t_motionStep& step)
    {
        PointMass particle;
        particle.setMass(2);
        particle.setPosition({2, 1, -2});
        particle.setVelocity({0.5, -1, 0});
        particle.setForce({2, 4, -6});
        const Vec3 gravity{0, -1, 2};
        step(particle, gravity, MotionStage::Velocity, 0.25);
        checkMotion(particle.velocity(), {0.75, -0.75, -0.25}, "velocity at half step");
        checkMotion(particle.position(), {2, 1, -2}, "kick preserves position");
        step(particle, gravity, MotionStage::Pose, 0.5);
        checkMotion(particle.position(), {2.375, 0.625, -2.125}, "constant-acceleration position");
        step(particle, gravity, MotionStage::Velocity, 0.25);
        checkMotion(particle.velocity(), {1, -0.5, -0.5}, "constant-acceleration velocity");
        checkMotion(particle.force(), {2, 4, -6}, "kick and drift preserve accumulated force");

        // A unit harmonic oscillator samples the force again after each position update.
        particle = {};
        particle.setMass(1);
        particle.setPosition(Vec3::unitX());
        particle.setForce(-particle.position());
        for (int index = 0; index < 2; ++index)
        {
            step(particle, {}, MotionStage::Velocity, 0.25);
            step(particle, {}, MotionStage::Pose, 0.5);
            particle.setForce(-particle.position());
            step(particle, {}, MotionStage::Velocity, 0.25);
        }
        checkMotion(particle.position(), {0.53125, 0, 0}, "two-step oscillator position");
        checkMotion(particle.velocity(), {-0.8203125, 0, 0}, "two-step oscillator velocity");

        particle.setInfiniteMass();
        particle.setVelocity({2, 3, 4});
        step(particle, gravity, MotionStage::Velocity, 0.5);
        checkMotion(particle.velocity(), {2, 3, 4}, "infinite mass ignores gravity and force");
        step(particle, gravity, MotionStage::Pose, 0.5);
        checkMotion(particle.position(), {1.53125, 1.5, 2}, "infinite point drifts with prescribed velocity");
    }

    template <class t_motionStep>
    void checkSphereMotion(const t_motionStep& step)
    {
        ParticleMaterialStorage particleMaterials(1);
        particleMaterials.host(0).setDensity(15 / (4 * k_pi));
        Sphere sphere;
        sphere.setRadiusAndParticleMaterialIndex(particleMaterials, 1, 0); // m=5, I=2 on each principal axis.
        sphere.setOrientation({0.5, 0.5, 0.5, 0.5});
        sphere.setAngularVelocity({2, 3, -5});
        step(sphere, {}, MotionStage::Velocity, 0.5);
        checkMotion(sphere.angularVelocity(), {2, 3, -5}, "isotropic inertia has zero gyroscopic acceleration");
        sphere.setTorque({4, -8, 2});
        step(sphere, {}, MotionStage::Velocity, 0.5);
        checkMotion(sphere.angularVelocity(), {3, 1, -4.5}, "sphere world angular acceleration");
        requireMotion(sphere.particleMaterialIndex() == 0 && sphere.radius() == 1, "sphere shape and binding preserved");
    }

    template <class t_motionStep>
    void checkRigidBodyMotion(const t_motionStep& step)
    {
        LevelSetParticle particle;
        static_cast<RigidBody&>(particle).setMassAndInertia(Mat3::diagonal({2, 3, 4}), 2);
        const Quaternion initialOrientation{0.5, 0.5, 0.5, 0.5};
        particle.setOrientation(initialOrientation);
        particle.setAngularVelocity({1, 2, 3});
        particle.setTorque({2, -1, 5});
        particle.setForce({4, 0, 0});
        const Vec3 gravity{0, -4, 0};
        step(particle, gravity, MotionStage::Velocity, 0.25);
        // This orientation cyclically permutes the axes. I_world=(4,2,3) during the torque kick.
        checkMotion(particle.angularVelocity(), {1.125, 1.875, 41.0 / 12}, "fixed-orientation world torque kick");
        checkMotion(particle.velocity(), {0.5, -1, 0}, "rigid-body linear kick");
        checkMotion(particle.orientation(), initialOrientation, "kick preserves orientation");
        checkMotion(particle.torque(), {2, -1, 5}, "kick preserves applied torque");

        particle.setTorque({});
        particle.setAngularVelocity({1, 2, 3});
        step(particle, {}, MotionStage::Velocity, 0.25);
        checkMotion(particle.angularVelocity(), {1, 2, 3}, "torque-free kick with fixed orientation");

        particle.setInfiniteMass();
        particle.setTorque({4, -3, 2});
        particle.setAngularVelocity({2, 0, 0});
        particle.setVelocity({3, 4, -1});
        particle.setPosition({1, 2, 0});
        step(particle, gravity, MotionStage::Velocity, 1);
        checkMotion(particle.velocity(), {3, 4, -1}, "kinematic linear velocity");
        checkMotion(particle.angularVelocity(), {2, 0, 0}, "kinematic angular velocity");
        step(particle, {}, MotionStage::Pose, 1);
        checkMotion(particle.position(), {4, 6, -1}, "prescribed rigid translation");
        const Real inverseSqrtTwo = 1 / std::sqrt(2.0);
        checkMotion(particle.orientation(), {0, inverseSqrtTwo, 0, inverseSqrtTwo}, "world rotation acts on the left");
        checkMotion(norm(particle.orientation()), 1, "unit orientation after drift");

        const auto beforeZeroStep = particle;
        step(particle, gravity, MotionStage::Pose, 0);
        step(particle, gravity, MotionStage::Velocity, 0);
        requireMotion(particle.orientation() == beforeZeroStep.orientation() &&
                          particle.position() == beforeZeroStep.position() &&
                          particle.angularVelocity() == beforeZeroStep.angularVelocity() &&
                          particle.velocity() == beforeZeroStep.velocity(), "zero interval preserves the exact state");

        step(particle, {}, MotionStage::Pose, -1);
        checkMotion(particle.position(), {1, 2, 0}, "negative drift reverses prescribed translation");
        checkMotion(particle.orientation(), initialOrientation, "negative drift reverses prescribed rotation");
    }
} // namespace fundem::test
