/// @file ContactFunctionCases.h
#pragma once

#include "execution/sharedCore/contactFunction.h"
#include "interaction/types/LevelSetContact.h"
#include "interaction/types/SphereRelatedContact.h"
#include "material/types/LevelSetContactMaterial.h"
#include "material/types/LinearContactMaterial.h"
#include "material/types/ParticleMaterial.h"
#include "particle/types/LevelSetParticle.h"
#include "particle/types/Sphere.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace fundem::test
{
    inline void evaluateSphereContact(
        SphereRelatedContact& contact,
        const Sphere& master,
        const LevelSetParticle& slave,
        const LinearContactMaterial& pair,
        const ParticleMaterial& masterParticleMaterial,
        const ParticleMaterial& slaveParticleMaterial,
        Real timeStep)
    {
        const bool usesHertzLaw = !pair.isStiffnessEnabled();
        Real normalStiffness = pair.normalStiffness();
        Real slidingStiffness = pair.slidingStiffness();
        Real rollingStiffness = pair.rollingStiffness();
        Real torsionalStiffness = pair.torsionalStiffness();
        if (usesHertzLaw)
        {
            computeHertzMindlinStiffness(normalStiffness, slidingStiffness, rollingStiffness, torsionalStiffness,
                masterParticleMaterial.youngModulus(), masterParticleMaterial.poissonRatio(), slaveParticleMaterial.youngModulus(),
                slaveParticleMaterial.poissonRatio(), contact.effectiveRadius(), contact.overlap());
        }

        Real normalDamping = pair.normalDampingCoefficient();
        Real slidingDamping = pair.slidingDampingCoefficient();
        Real rollingDamping = pair.rollingDampingCoefficient();
        Real torsionalDamping = pair.torsionalDampingCoefficient();
        if (!pair.isDashpotDampingEnabled())
        {
            computeSphereContactDamping(normalDamping, slidingDamping, rollingDamping, torsionalDamping,
                usesHertzLaw, pair.dissipationCoefficient(), contact.effectiveMass(),
                normalStiffness, slidingStiffness, rollingStiffness, torsionalStiffness);
        }

        const Vec3 relativeVelocity = computeRelativeContactVelocity(contact.point(),
            master.position(), master.velocity(), master.angularVelocity(),
            slave.position(), slave.velocity(), slave.angularVelocity());
        Real normalLoad;
        Vec3 slidingSpring = contact.slidingSpringDeformation();
        contact.setForce(updateContactForceAndSpring(
            slidingSpring, normalLoad,
            contact.normal(), relativeVelocity, contact.overlap(),
            normalStiffness, slidingStiffness,
            normalDamping, slidingDamping,
            pair.slidingFrictionCoefficient(), timeStep));
        contact.setNormalForceMagnitude(normalLoad);
        contact.setNormalElasticEnergy(computeNormalContactEnergy(contact.overlap(), normalStiffness, usesHertzLaw));
        contact.setSlidingElasticEnergy(computeSpringElasticEnergy(slidingSpring, slidingStiffness));
        contact.setSlidingSpringDeformation(slidingSpring);

        const Vec3 relativeAngularVelocity = master.angularVelocity() - slave.angularVelocity();
        Vec3 rollingSpring = contact.rollingSpringDeformation();
        Vec3 torsionalSpring = contact.torsionalSpringDeformation();
        contact.setTorque(updateSphereContactTorqueAndSprings(
            rollingSpring, torsionalSpring,
            contact.normal(), relativeAngularVelocity, contact.effectiveRadius(), normalLoad,
            rollingStiffness, torsionalStiffness,
            rollingDamping, torsionalDamping,
            pair.rollingFrictionCoefficient(), pair.torsionalFrictionCoefficient(), timeStep));
        contact.setRollingSpringDeformation(rollingSpring);
        contact.setTorsionalSpringDeformation(torsionalSpring);
        contact.setRollingElasticEnergy(computeSpringElasticEnergy(rollingSpring, rollingStiffness));
        contact.setTorsionalElasticEnergy(computeSpringElasticEnergy(torsionalSpring, torsionalStiffness));
    }

    inline void evaluateLevelSetContact(
        LevelSetContact& contact,
        const LevelSetParticle& master,
        const LevelSetParticle& slave,
        const LevelSetContactMaterial& pair,
        Real timeStep)
    {
        Real normalStiffness = pair.normalStiffnessPerUnitArea();
        Real tangentialStiffness = pair.tangentialStiffnessPerUnitArea();
        Real normalDamping = pair.normalDampingCoefficient();
        Real tangentialDamping = pair.tangentialDampingCoefficient();
        computeLevelSetContactCoefficients(normalStiffness, tangentialStiffness, normalDamping, tangentialDamping,
            contact.area(), contact.effectiveMass(), master.inverseMass(), slave.inverseMass(),
            pair.isDashpotDampingEnabled(), pair.dissipationCoefficient());

        const Vec3 relativeVelocity = computeRelativeContactVelocity(contact.point(),
            master.position(), master.velocity(), master.angularVelocity(),
            slave.position(), slave.velocity(), slave.angularVelocity());
        Vec3 tangentialSpring = contact.tangentialSpringDeformation();
        Real normalLoad;
        contact.setForce(updateContactForceAndSpring(
            tangentialSpring, normalLoad,
            contact.normal(), relativeVelocity, contact.overlap(),
            normalStiffness, tangentialStiffness,
            normalDamping, tangentialDamping,
            pair.tangentialFrictionCoefficient(), timeStep));
        contact.setNormalForceMagnitude(normalLoad);
        contact.setNormalElasticEnergy(computeNormalContactEnergy(contact.overlap(), normalStiffness, false));
        contact.setTangentialSpringDeformation(tangentialSpring);
        contact.setTangentialElasticEnergy(computeSpringElasticEnergy(tangentialSpring, tangentialStiffness));
    }

    inline void checkValue(Real actual, Real expected, const char* label)
    {
        if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-11 * (1 + std::abs(expected)))
        {
            std::fprintf(stderr, "%s: expected %.17g, got %.17g\n", label, expected, actual);
            std::exit(EXIT_FAILURE);
        }
    }

    inline void checkValue(const Vec3& actual, const Vec3& expected, const char* label)
    {
        checkValue(actual.x, expected.x, label);
        checkValue(actual.y, expected.y, label);
        checkValue(actual.z, expected.z, label);
    }

    template <class t_contactEvaluator>
    void checkSphereNumericalLimits(const t_contactEvaluator& evaluate)
    {
        SphereRelatedContact contact;
        Sphere master;
        LevelSetParticle slave;
        LinearContactMaterial pair;
        Real timeStep{1};
        const auto evaluateContact = [&]
        {
            evaluate(contact, master, slave, pair, ParticleMaterial{}, ParticleMaterial{}, timeStep);
        };

        contact.setNormal(Vec3::unitZ());
        contact.setOverlap(1);
        contact.setEffectiveRadius(0.5);
        pair.setStiffnessEnabled(true);
        pair.setNormalStiffness(1);
        pair.setSlidingStiffness(1);
        pair.setSlidingFrictionCoefficient(1);

        // A common translation must leave spin-induced slip at the contact point unchanged.
        contact.setPoint(Vec3::unitY());
        master.setAngularVelocity(-Vec3::unitZ());
        for (const Real commonSpeed : {0.0, 0x1p53})
        {
            master.setVelocity(commonSpeed * Vec3::unitX());
            slave.setVelocity(commonSpeed * Vec3::unitX());
            contact.setSlidingSpringDeformation({});
            evaluateContact();
            checkValue(contact.slidingSpringDeformation(), Vec3::unitX(), "sphere slip under common translation");
            checkValue(contact.force(), {-1, 0, 1}, "sphere force under common translation");
        }

        // Coulomb return preserves both components of the sliding direction and saturates torsion.
        contact.setPoint({});
        contact.setSlidingSpringDeformation({});
        timeStep = 2;
        master.setVelocity({10, -10, 0});
        slave.setVelocity({});
        master.setAngularVelocity({0, 0, 10});
        pair.setTorsionalStiffness(1);
        pair.setTorsionalFrictionCoefficient(1);
        evaluateContact();
        const Real diagonal = 1 / std::sqrt(2.0);
        checkValue(contact.slidingSpringDeformation(), {diagonal, -diagonal, 0}, "limited sliding increment");
        checkValue(contact.torsionalSpringDeformation(), Vec3::unitZ(), "limited torsional increment");
        checkValue(contact.force(), {-diagonal, diagonal, 1}, "sliding force at Coulomb limit");
        checkValue(contact.torque(), -Vec3::unitZ(), "torsional torque at Coulomb limit");
        checkValue(contact.slidingElasticEnergy(), 0.5, "saturated sliding energy");
        checkValue(contact.torsionalElasticEnergy(), 0.5, "saturated torsional energy");

        // With zero spring stiffness the dashpot alone must reach the finite Coulomb limit.
        master.setAngularVelocity({});
        master.setVelocity({2, 0, 0});
        pair.setNormalStiffness(1);
        pair.setSlidingStiffness(0);
        pair.setDashpotDampingEnabled(true);
        pair.setSlidingDampingCoefficient(1);
        evaluateContact();
        checkValue(contact.force(), {-1, 0, 1}, "pure dashpot at Coulomb limit");

        // This exact input used to choose opposite tangent directions on CPU and CUDA.
        timeStep = 0;
        master.setVelocity({});
        pair.setDashpotDampingEnabled(false);
        pair.setNormalStiffness(10);
        pair.setSlidingStiffness(1);
        pair.setRollingStiffness(1);
        pair.setRollingFrictionCoefficient(1);
        const Vec3 normal{0.72375474036685272, -0.50968192746829577, 0.46519179765846302};
        const Vec3 history{0.72375474036646126, -0.5096819274682961, 0.46519179765907176};
        contact.setNormal(normal);
        contact.setSlidingSpringDeformation(history);
        contact.setRollingSpringDeformation(-history);
        evaluateContact();
        const Vec3 sliding = contact.slidingSpringDeformation();
        checkValue(norm(sliding), norm(history), "threshold projection retains spring length");
        checkValue(dot(sliding, normal), 0, "threshold projection is tangent");
        checkValue(contact.rollingSpringDeformation(), -sliding, "threshold projection preserves reversal");
    }

    template <class t_contactEvaluator>
    void checkLinearContactForces(const t_contactEvaluator& evaluate)
    {
        SphereRelatedContact contact;
        Sphere master;
        LevelSetParticle slave;
        LinearContactMaterial pair;
        const auto evaluateContact = [&]
        {
            evaluate(contact, master, slave, pair, ParticleMaterial{}, ParticleMaterial{}, 0.25);
        };

        contact.setParticleIndices(11, 21);
        contact.setPoint(Vec3::unitX());
        contact.setNormal(Vec3::unitZ());
        contact.setOverlap(0.1);
        contact.setEffectiveRadius(0.5);
        contact.setEffectiveMass(4);
        master.setVelocity({5, -1, 6});
        slave.setVelocity({1, 0, 1});
        master.setAngularVelocity({0, 3, 2});
        slave.setAngularVelocity({0, 1, 1});
        // The two lever arms give relative point velocity (4,0,3) and relative spin (0,2,1).
        pair.setStiffnessEnabled(true);
        pair.setNormalStiffness(100);
        pair.setSlidingStiffness(20);
        pair.setRollingStiffness(4);
        pair.setTorsionalStiffness(8);
        pair.setSlidingFrictionCoefficient(0.2);
        pair.setRollingFrictionCoefficient(1);
        pair.setTorsionalFrictionCoefficient(1);
        pair.setNormalDampingCoefficient(20);
        pair.setSlidingDampingCoefficient(2);
        pair.setDashpotDampingEnabled(true);
        evaluateContact();
        checkValue(contact.force(), {-10, 0, -50}, "separating signed force and sliding limit");
        checkValue(contact.normalForceMagnitude(), 50, "absolute friction load");
        checkValue(contact.normalElasticEnergy(), 0.5, "linear normal energy");
        checkValue(contact.slidingSpringDeformation(), {0.5, 0, 0}, "Coulomb-corrected displacement");
        checkValue(contact.slidingElasticEnergy(), 2.5, "returned sliding energy");
        checkValue(contact.rollingSpringDeformation(), {0.25, 0, 0}, "radius-scaled rolling displacement");
        checkValue(contact.torsionalSpringDeformation(), {0, 0, 0.25}, "diameter-scaled torsional displacement");
        checkValue(contact.torque(), {0, -0.5, -2}, "direct rolling and torsional torque");
        checkValue(contact.rollingElasticEnergy(), 0.125, "rolling energy");
        checkValue(contact.torsionalElasticEnergy(), 0.25, "torsional energy");

        contact.setOverlap(0);
        evaluateContact();
        checkValue(contact.force(), {}, "inactive sphere force");
        checkValue(contact.torque(), {}, "inactive sphere torque");
        checkValue(contact.normalForceMagnitude(), 0, "inactive sphere normal load");
        checkValue(contact.normalElasticEnergy(), 0, "inactive normal energy");
        checkValue(contact.slidingElasticEnergy(), 0, "inactive sliding energy");
        checkValue(contact.rollingElasticEnergy(), 0, "inactive rolling energy");
        checkValue(contact.torsionalElasticEnergy(), 0, "inactive torsional energy");
        checkValue(contact.slidingSpringDeformation(), {}, "inactive sliding history");
        checkValue(contact.rollingSpringDeformation(), {}, "inactive rolling history");
        checkValue(contact.torsionalSpringDeformation(), {}, "inactive torsional history");
        checkValue(contact.masterParticleIndex(), 11, "master row preserved");
        checkValue(contact.slaveParticleIndex(), 21, "slave row preserved");
    }

    template <class t_contactEvaluator>
    void checkSphereDashpots(const t_contactEvaluator& evaluate)
    {
        SphereRelatedContact contact;
        Sphere master;
        LevelSetParticle slave;
        LinearContactMaterial pair;
        Real timeStep{0.25};
        const auto evaluateContact = [&]
        {
            evaluate(contact, master, slave, pair, ParticleMaterial{}, ParticleMaterial{}, timeStep);
        };

        contact.setNormal(Vec3::unitZ());
        contact.setOverlap(0.1);
        contact.setEffectiveMass(4);
        contact.setEffectiveRadius(0.5);
        pair.setStiffnessEnabled(true);
        pair.setNormalStiffness(100);
        pair.setDissipationCoefficient(0.25);
        pair.setNormalDampingCoefficient(1000);
        master.setVelocity({0, 0, 2});
        evaluateContact();
        checkValue(contact.force(), {0, 0, -10}, "derived linear damping ignores stored explicit dashpot");

        // A perpendicular dashpot has only 8 N of room next to a 6 N elastic force in a 10 N disk.
        timeStep = 0;
        master.setVelocity({0, 10, 0});
        pair.setSlidingStiffness(10);
        pair.setSlidingFrictionCoefficient(1);
        pair.setSlidingDampingCoefficient(10);
        pair.setDashpotDampingEnabled(true);
        contact.setSlidingSpringDeformation({0.6, 0, 0});
        evaluateContact();
        checkValue(contact.force(), {-6, -8, 10}, "dashpot clipped inside the Coulomb disk");
        checkValue(contact.slidingSpringDeformation(), {0.6, 0, 0}, "dashpot preserves sticking spring history");
        checkValue(contact.slidingElasticEnergy(), 1.8, "dashpot preserves elastic energy");
    }

    template <class t_contactEvaluator>
    void checkSphereSpringRotation(const t_contactEvaluator& evaluate)
    {
        SphereRelatedContact contact;
        Sphere master;
        LevelSetParticle slave;
        LinearContactMaterial pair;
        const auto evaluateContact = [&]
        {
            evaluate(contact, master, slave, pair, ParticleMaterial{}, ParticleMaterial{}, 0.25);
        };

        // The contact frame turns 60 degrees about Y with no relative motion or frictional yielding.
        const Real sine60 = std::sqrt(3.0) / 2;
        const Vec3 rotatedNormal{sine60, 0, 0.5};
        const Vec3 rotatedTangent{0.5, 0, -sine60};
        contact.setNormal(Vec3::unitZ());
        contact.setOverlap(0.1);
        contact.setEffectiveRadius(0.5);
        contact.setSlidingSpringDeformation(0.25 * Vec3::unitX());
        contact.setRollingSpringDeformation(0.125 * Vec3::unitX());
        contact.setTorsionalSpringDeformation(0.5 * Vec3::unitZ());
        pair.setStiffnessEnabled(true);
        pair.setNormalStiffness(100);
        pair.setSlidingStiffness(20);
        pair.setRollingStiffness(4);
        pair.setTorsionalStiffness(8);
        pair.setSlidingFrictionCoefficient(1);
        pair.setRollingFrictionCoefficient(1);
        pair.setTorsionalFrictionCoefficient(1);
        evaluateContact();
        const Real slidingEnergyBeforeRotation = contact.slidingElasticEnergy();
        const Real rollingEnergyBeforeRotation = contact.rollingElasticEnergy();
        contact.setNormal(rotatedNormal);
        evaluateContact();
        checkValue(contact.slidingSpringDeformation(), 0.25 * rotatedTangent, "rotated sliding history");
        checkValue(contact.rollingSpringDeformation(), 0.125 * rotatedTangent, "rotated rolling history");
        checkValue(contact.slidingElasticEnergy(), slidingEnergyBeforeRotation, "sliding energy after rotation");
        checkValue(contact.rollingElasticEnergy(), rollingEnergyBeforeRotation, "rolling energy after rotation");
        checkValue(contact.torsionalSpringDeformation(), 0.25 * rotatedNormal, "torsion follows axial projection");

        // A spring parallel to the new normal has no preferred tangent. Repeat to check reproducibility.
        contact.setSlidingSpringDeformation(0.25 * rotatedNormal);
        contact.setRollingSpringDeformation(0.125 * rotatedNormal + 1e-18 * Vec3::unitY());
        const SphereRelatedContact parallelHistory = contact;
        evaluateContact();
        const Vec3 slidingHistory = contact.slidingSpringDeformation();
        const Vec3 rollingHistory = contact.rollingSpringDeformation();
        checkValue(norm(slidingHistory), 0.25, "parallel sliding history retains length");
        checkValue(norm(rollingHistory), 0.125, "near-parallel rolling history retains length");
        checkValue(dot(slidingHistory, contact.normal()), 0, "parallel sliding history is tangent");
        checkValue(dot(rollingHistory, contact.normal()), 0, "near-parallel rolling history is tangent");
        contact = parallelHistory;
        evaluateContact();
        checkValue(contact.slidingSpringDeformation(), slidingHistory, "repeatable parallel sliding direction");
        checkValue(contact.rollingSpringDeformation(), rollingHistory, "repeatable near-parallel rolling direction");
    }

    template <class t_contactEvaluator>
    void checkHertzMindlinResponse(const t_contactEvaluator& evaluate)
    {
        SphereRelatedContact contact;
        Sphere master;
        LevelSetParticle slave;
        LinearContactMaterial pair;
        ParticleMaterial masterParticleMaterial;
        ParticleMaterial slaveParticleMaterial;
        const auto evaluateContact = [&]
        {
            evaluate(contact, master, slave, pair, masterParticleMaterial, slaveParticleMaterial, 0.1);
        };

        contact.setNormal(Vec3::unitZ());
        contact.setOverlap(0.04);
        contact.setEffectiveMass(4);
        contact.setEffectiveRadius(0.25);
        masterParticleMaterial.setYoungModulus(120);
        slaveParticleMaterial.setYoungModulus(240);
        pair.setDissipationCoefficient(0.25);
        pair.setSlidingFrictionCoefficient(10);
        master.setVelocity({1, 0, 1});
        evaluateContact();
        const Real elasticNormalForce = (4.0 / 3.0) * 80 * 0.1 * 0.04;
        // E*=80, G*=20, contact radius=0.1. Both normal tangent and Mindlin stiffness are 16.
        const Real dashpot = 4 * std::sqrt(5.0 / 6.0);
        checkValue(contact.force(), {-1.6 - dashpot, 0, elasticNormalForce - dashpot}, "Hertz and Mindlin damping");
        checkValue(contact.normalElasticEnergy(), 0.4 * elasticNormalForce * 0.04, "integrated Hertz energy");
        checkValue(contact.slidingElasticEnergy(), 0.08, "Mindlin spring energy");
    }

    template <class t_contactEvaluator>
    void checkSphereContactResponse(const t_contactEvaluator& evaluate)
    {
        checkLinearContactForces(evaluate);
        checkSphereDashpots(evaluate);
        checkSphereSpringRotation(evaluate);
        checkHertzMindlinResponse(evaluate);
        checkSphereNumericalLimits(evaluate);
    }

    template <class t_contactEvaluator>
    void checkNodalForceDistribution(const t_contactEvaluator& evaluate)
    {
        LevelSetContact contact;
        LevelSetParticle master;
        LevelSetParticle slave;
        LevelSetContactMaterial pair;
        const auto evaluateContact = [&]
        {
            evaluate(contact, master, slave, pair, 0.25);
        };

        contact.setNormal(Vec3::unitZ());
        contact.setOverlap(0.2);
        contact.setGlobalSurfaceNodeIndex(18);
        master.setVelocity({2, 0, 1});
        static_cast<RigidBody&>(master).setMassAndInertia(Mat3::identity(), 8);
        static_cast<RigidBody&>(slave).setMassAndInertia(Mat3::identity(), 8);
        pair.setNormalStiffnessPerUnitArea(100);
        pair.setTangentialStiffnessPerUnitArea(40);
        pair.setNormalDampingCoefficient(8);
        pair.setTangentialDampingCoefficient(4);
        pair.setTangentialFrictionCoefficient(5);
        pair.setDissipationCoefficient(0.25);
        for (const bool explicitDashpot : {true, false})
        {
            pair.setDashpotDampingEnabled(explicitDashpot);
            Vec3 pairForce{};
            for (const Real fraction : {0.25, 0.75})
            {
                contact.setArea(fraction);
                contact.setEffectiveMass(4 * fraction);
                contact.setTangentialSpringDeformation({});
                evaluateContact();
                const Real normalForce = explicitDashpot ? 12 : 10;
                const Real tangentialForce = explicitDashpot ? -28 : -20 - std::sqrt(160.0);
                checkValue(contact.force(), fraction * Vec3{tangentialForce, 0, normalForce}, "node load");
                checkValue(contact.normalForceMagnitude(), fraction * normalForce, "node normal magnitude");
                checkValue(contact.normalElasticEnergy(), 2 * fraction, "node normal energy");
                checkValue(contact.tangentialElasticEnergy(), 5 * fraction, "node tangential energy");
                checkValue(contact.tangentialSpringDeformation(), {0.5, 0, 0}, "node spring history");
                pairForce += contact.force();
            }
            checkValue(pairForce.z, explicitDashpot ? 12 : 10, "sum of split nodal loads");
        }
        contact.setOverlap(-0.1);
        evaluateContact();
        checkValue(contact.force(), {}, "inactive node force");
        checkValue(contact.normalElasticEnergy(), 0, "inactive node normal energy");
        checkValue(contact.tangentialElasticEnergy(), 0, "inactive node tangential energy");
        checkValue(contact.tangentialSpringDeformation(), {}, "inactive node history");
        checkValue(contact.globalSurfaceNodeIndex(), 18, "node association preserved");

        contact.setOverlap(0.2);
        contact.setTangentialSpringDeformation(Vec3::unitX());
        contact.setArea(0);
        pair.setDashpotDampingEnabled(true);
        evaluateContact();
        checkValue(contact.force(), {}, "zero-area node carries no force");
        checkValue(contact.normalElasticEnergy(), 0, "zero-area node releases the normal spring");
        checkValue(contact.tangentialSpringDeformation(), {}, "zero-area node releases tangential history");
    }

    template <class t_contactEvaluator>
    void checkNodeSpringRotation(const t_contactEvaluator& evaluate)
    {
        LevelSetContact contact;
        LevelSetParticle master;
        LevelSetParticle slave;
        LevelSetContactMaterial pair;
        Real timeStep{0.25};
        const auto evaluateContact = [&]
        {
            evaluate(contact, master, slave, pair, timeStep);
        };

        // A node spring shares the same tangential transport, followed by the new displacement increment.
        contact.setNormal(Vec3::unitZ());
        contact.setOverlap(0.2);
        contact.setArea(0.5);
        contact.setTangentialSpringDeformation(0.25 * Vec3::unitX());
        pair.setNormalStiffnessPerUnitArea(100);
        pair.setTangentialStiffnessPerUnitArea(40);
        pair.setTangentialFrictionCoefficient(1);
        evaluateContact();
        const Real energyBeforeRotation = contact.tangentialElasticEnergy();
        const Real sine60 = std::sqrt(3.0) / 2;
        contact.setNormal({sine60, 0, 0.5});
        evaluateContact();
        const Vec3 rotatedSpring = 0.25 * Vec3{0.5, 0, -sine60};
        checkValue(contact.tangentialSpringDeformation(), rotatedSpring, "rotated node spring");
        checkValue(contact.tangentialElasticEnergy(), energyBeforeRotation, "node energy after rotation");

        contact.setTangentialSpringDeformation(0.25 * Vec3::unitX());
        master.setVelocity(0.5 * Vec3::unitY());
        evaluateContact();
        checkValue(contact.tangentialSpringDeformation(), rotatedSpring + 0.125 * Vec3::unitY(),
                   "node displacement added after transport");

        timeStep = 1;
        contact.setNormal(Vec3::unitZ());
        contact.setPoint(Vec3::unitY());
        master.setAngularVelocity(-Vec3::unitZ());
        for (const Real commonSpeed : {0.0, 0x1p53})
        {
            master.setVelocity(commonSpeed * Vec3::unitX());
            slave.setVelocity(commonSpeed * Vec3::unitX());
            contact.setTangentialSpringDeformation({});
            evaluateContact();
            checkValue(contact.tangentialSpringDeformation(), {0.5, 0, 0}, "nodal slip under common translation");
            checkValue(contact.force(), {-10, 0, 10}, "nodal force under common translation");
        }
    }

    template <class t_contactEvaluator>
    void checkNodeContactResponse(const t_contactEvaluator& evaluate)
    {
        checkNodalForceDistribution(evaluate);
        checkNodeSpringRotation(evaluate);
    }
} // namespace fundem::test
