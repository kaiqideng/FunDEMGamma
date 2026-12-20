/// @file InteractionForceAssemblyCases.h
#pragma once

#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "material/storage/BondMaterialStorage.h"
#include "material/storage/LevelSetContactMaterialStorage.h"
#include "material/storage/LinearContactMaterialStorage.h"
#include "math/Indexing.h"

#include <cmath>
#include <stdexcept>

namespace fundem::test
{
    inline void setUpCoincidentBondAnchors(
        SphereStorage& spheres,
        SphereRelatedInteractionStorage& interactions,
        const BondMaterial& bondMaterial)
    {
        auto& master = spheres.host(0);
        auto& slave = spheres.host(1);
        master.setPosition({1.5, 0, 0});
        slave.setPosition({-1.5, 0, 0});
        spheres.host<PointMass::InverseMassField>(0) = 1;
        spheres.host<PointMass::InverseMassField>(1) = 1;

        Bond bond;
        bond.setReferenceLength(1);
        bond.setStiffness(8, 2, 3, 4);
        bond.setParticlePair(spheres, {}, Vec3::unitX(), 0, 1);
        bond.setBondMaterialIndexAndCrossSectionArea(bondMaterial, 0, 0);
        interactions.bonds().add(bond);

        // Both anchors now lie at (0, 1, 0). Their outward normals are -x and +y.
        master.setPosition({1, 1, 0});
        slave.setPosition({});
        slave.setOrientation({0.5, 0.5, 0.5, 0.5});
    }

    inline void checkCoincidentBondAnchorLoads(const SphereStorage& spheres)
    {
        const auto& master = spheres.host(0);
        const auto& slave = spheres.host(1);
        const Vec3 expectedForce = (8 / std::sqrt(2.0)) * Vec3{1, 1, 0};
        const Vec3 totalTorque = master.torque() + cross(master.position(), master.force()) +
                                 slave.torque() + cross(slave.position(), slave.force());
        if (!isNearlyEqual(master.force(), expectedForce) || !isNearlyEqual(slave.force(), -expectedForce) ||
            !isNearlyEqual(totalTorque, Vec3::zero()))
        {
            throw std::runtime_error("Coincident bond anchors must preserve compression and balance the internal torque");
        }
    }

    // Rows 0/1 and 2/3 represent the same physical pair with opposite master/slave assignments.
    inline void setUpReversedCollapsedBonds(
        SphereStorage& spheres,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const BondMaterial& bondMaterial,
        const Quaternion& rotation,
        bool coincidentCenters)
    {
        const Vec3 centerOffset = coincidentCenters ? Vec3::zero() : Vec3{0, 0.5, 0};
        const Quaternion halfTurn{0, 0, 0, 1};
        for (int first = 0; first < 4; first += 2)
        {
            auto& particleA = spheres.host(first);
            auto& particleB = spheres.host(first + 1);
            particleA.setRadiusAndParticleMaterialIndex(particleMaterials, 0.1, 0);
            particleB.setRadiusAndParticleMaterialIndex(particleMaterials, 0.1, 0);
            particleA.setPosition(Vec3::unitX());
            particleB.setPosition(-Vec3::unitX() - centerOffset);

            Bond bond;
            bond.setBondMaterialIndexAndCrossSectionArea(bondMaterial, 0, 0);
            bond.setReferenceLength(1);
            bond.setStiffness(8, 3, 0, 0);
            if (first == 0)
            {
                bond.setParticlePair(spheres, {}, Vec3::unitX(), first, first + 1);
            }
            else
            {
                bond.setParticlePair(spheres, {}, -Vec3::unitX(), first + 1, first);
            }
            interactions.bonds().add(bond);

            // Both anchors now lie at rotated (-0.5, 0, 0) and both inward normals point along rotated -x.
            particleA.setPosition({});
            particleB.setPosition(rotateUnit(rotation, centerOffset));
            particleA.setOrientation(rotation);
            particleB.setOrientation(rotation * halfTurn);
        }
    }

    inline void checkReversedCollapsedBonds(
        const SphereStorage& spheres,
        const Quaternion& rotation,
        bool coincidentCenters)
    {
        const Vec3 expectedForce = rotateUnit(rotation, coincidentCenters ? Vec3{8, 0, 0} : Vec3{0, -8, 0});
        const Vec3 expectedTorque = rotateUnit(rotation, coincidentCenters ? Vec3::zero() : Vec3{0, 0, 2.5});
        for (int first = 0; first < 4; first += 2)
        {
            const auto& particleA = spheres.host(first);
            const auto& particleB = spheres.host(first + 1);
            const Vec3 totalTorque = particleA.torque() + cross(particleA.position(), particleA.force()) +
                                     particleB.torque() + cross(particleB.position(), particleB.force());
            if (!isNearlyEqual(particleA.force(), expectedForce) || !isNearlyEqual(particleB.force(), -expectedForce) ||
                !isNearlyEqual(particleA.torque(), expectedTorque) || !isNearlyEqual(totalTorque, Vec3::zero()))
            {
                throw std::runtime_error("Collapsed bond loads changed under endpoint exchange or rigid rotation");
            }
        }
    }

    class InteractionForceAssemblyCase
    {
    public:
        static constexpr int k_nodeCount = 2048;
        static constexpr Real k_timeStep = 0.25;
        ParticleMaterialStorage particleMaterials_{2};
        BondMaterialStorage bondMaterials_{1};
        LinearContactMaterialStorage linearMaterials_{3};
        LevelSetContactMaterialStorage nodeMaterials_{3};
        SphereStorage spheres_{2};
        LevelSetParticleStorage levelSets_{2};
        SphereRelatedInteractionStorage spherePairs_;
        SphereRelatedInteractionStorage mixedPairs_;
        LevelSetInteractionStorage levelSetPairs_;

        InteractionForceAssemblyCase()
        {
            auto& bondMaterial = bondMaterials_.host(0);
            bondMaterial.setYoungModulus(8);
            spheres_.host(0).setPosition({1, 2, 0});
            levelSets_.host(0).setPosition({-1, 2, 0});
            Bond mixedBond;
            mixedBond.setReferenceLength(2);
            mixedBond.setParticlePair(spheres_, levelSets_, {}, Vec3::unitX(), 0, 0);
            require(isNearlyEqual(mixedBond.normal(), Vec3::unitX()), "bond normal at binding");
            mixedBond.setBondMaterialIndexAndCrossSectionArea(bondMaterial, 0, 0);
            mixedBond.setStiffness(0, 4, 0, 0);
            mixedBond.setForce({99, 0, 0});
            mixedBond.setSectionTorque({1, 2, 3});
            mixedPairs_.bonds().add(mixedBond);
            mixedPairs_.bonds().host<Bond::DamageFactorField>(0) = 0.5;

            // Both endpoint offsets turn from -2y to +2y. The new bond axis points along +y.
            spheres_.host(0).setOrientation({0, 0, 0, 1});
            levelSets_.host(0).setOrientation({0, 0, 0, 1});
            spheres_.host(0).setPosition({});
            spheres_.host(1).setPosition({1.5, 0, 0});
            levelSets_.host(0).setPosition({0, -2, 0});
            levelSets_.host(1).setPosition({2, -2, 0});
            spheres_.host<PointMass::InverseMassField>(0) = 1;
            spheres_.host(1).setInfiniteMass();
            levelSets_.host<PointMass::InverseMassField>(0) = 1;
            levelSets_.host<PointMass::InverseMassField>(1) = 1;

            // Binding at a shorter separation then moving sphere 1 by +0.5 stretches this bond.
            Bond sphereBond;
            sphereBond.setReferenceLength(1);
            sphereBond.setBondMaterialIndexAndCrossSectionArea(bondMaterial, 0, 0);
            sphereBond.setStiffness(4, 0, 0, 0);
            sphereBond.setParticlePair(spheres_, {0.75, 0, 0}, -Vec3::unitX(), 0, 1);
            require(isNearlyEqual(sphereBond.point(), {0.75, 0, 0}), "bond point at binding");
            spherePairs_.bonds().add(sphereBond);
            spheres_.host(1).setPosition({2, 0, 0});

            // The two anchors are at the particle centers. A quarter turn at the slave gives pure torsion.
            Bond levelSetBond;
            levelSetBond.setReferenceLength(2);
            levelSetBond.setBondMaterialIndexAndCrossSectionArea(bondMaterial, 0, 0);
            levelSetBond.setStiffness(0, 0, 0, 3);
            levelSetBond.setParticlePair(levelSets_, {1, -2, 0}, -Vec3::unitX(), 0, 1);
            levelSetPairs_.bonds().add(levelSetBond);
            levelSets_.host(1).setOrientation(Quaternion::fromUnitAxisAngle(Vec3::unitX(), k_halfPi));

            mixedBond.setAxialElasticEnergy(1);
            mixedBond.setShearElasticEnergy(2);
            mixedBond.setBendingElasticEnergy(3);
            mixedBond.setTorsionalElasticEnergy(4);
            const auto brokenRow = mixedPairs_.bonds().add(mixedBond);
            mixedPairs_.bonds().host<Bond::DamageFactorField>(brokenRow) = 1;

            particleMaterials_.host(0).setYoungModulus(12);
            particleMaterials_.host(1).setYoungModulus(36);
            for (int second = 0; second < 2; ++second)
            {
                particleMaterials_.host(second).setDensity(1);
                for (int first = 0; first <= second; ++first)
                {
                    const auto pair = unorderedPairIndex(first, second);
                    linearMaterials_.host(pair).setParticleMaterialIndices(particleMaterials_, first, second);
                    nodeMaterials_.host(pair).setParticleMaterialIndices(particleMaterials_, first, second);
                    nodeMaterials_.host(pair).setNormalStiffnessPerUnitArea(8);
                    nodeMaterials_.host(pair).setTangentialStiffnessPerUnitArea(4);
                }
            }
            auto& linear = linearMaterials_.host(2);
            linear.setStiffnessEnabled(true);
            linear.setNormalStiffness(8);
            linear.setSlidingStiffness(4);
            linear.setRollingStiffness(4);
            linear.setTorsionalStiffness(2);
            linear.setDashpotDampingEnabled(true);
            linear.setSlidingDampingCoefficient(2);
            linear.setSlidingFrictionCoefficient(10);
            linear.setRollingFrictionCoefficient(10);
            linear.setTorsionalFrictionCoefficient(10);
            linearMaterials_.host(1).setDissipationCoefficient(0.5);
            auto& nodal = nodeMaterials_.host(1);
            nodal.setDashpotDampingEnabled(true);
            nodal.setNormalDampingCoefficient(2);
            nodal.setTangentialDampingCoefficient(1);
            nodal.setTangentialFrictionCoefficient(10);

            spheres_.host<Sphere::ParticleMaterialIndexField>(0) = 1;
            spheres_.host<Sphere::ParticleMaterialIndexField>(1) = 1;
            levelSets_.host<LevelSetParticle::ParticleMaterialIndexField>(0) = 1;
            levelSets_.host<LevelSetParticle::ParticleMaterialIndexField>(1) = 0;
            spheres_.host(0).setAngularVelocity({1, 0, 1});
            levelSets_.host(0).setVelocity({1, 0, 0});
            levelSets_.host(1).setVelocity({0, -1, 0});
            SphereRelatedContact contact;
            contact.setParticleIndices(0, 1);
            contact.setPoint({1, 0, 0});
            contact.setNormal(-Vec3::unitX());
            contact.setOverlap(0.5);
            contact.setEffectiveMass(1);
            contact.setEffectiveRadius(0.5);
            contact.setForce({99, 0, 0});
            contact.setTorque({0, 99, 0});
            spherePairs_.contacts().add(contact);
            contact.setOverlap(0);
            contact.setNormalForceMagnitude(99);
            contact.setNormalElasticEnergy(99);
            contact.setSlidingElasticEnergy(99);
            contact.setRollingElasticEnergy(99);
            contact.setTorsionalElasticEnergy(99);
            contact.setSlidingSpringDeformation(Vec3::one());
            contact.setRollingSpringDeformation(Vec3::one());
            contact.setTorsionalSpringDeformation(Vec3::one());
            spherePairs_.contacts().add(contact);
            spherePairs_.contacts().add(contact); // Inactive tail must keep its old response.
            spherePairs_.contactRanges().resizeHost(2);
            setRange(spherePairs_.contactRanges().host(0), 2, 2);
            setRange(spherePairs_.contactRanges().host(1), 0, 2);

            contact = SphereRelatedContact{};
            contact.setParticleIndices(1, 1);
            contact.setPoint({2, -1, 1});
            contact.setNormal(Vec3::unitY());
            contact.setOverlap(0.25);
            contact.setEffectiveMass(1);
            contact.setEffectiveRadius(1);
            mixedPairs_.contacts().add(contact);
            mixedPairs_.contactRanges().resizeHost(2);
            setRange(mixedPairs_.contactRanges().host(1), 1, 1);

            LevelSetContact nodeContact;
            nodeContact.setParticleIndices(0, 1);
            nodeContact.setPoint({1, -1, 0});
            nodeContact.setNormal(-Vec3::unitX());
            nodeContact.setOverlap(0.5);
            nodeContact.setArea(0.25);
            nodeContact.setEffectiveMass(0.5 / k_nodeCount);
            nodeContact.setForce({99, 0, 0});
            levelSetPairs_.nodeContactRanges().resizeHost(k_nodeCount);
            for (int row = 0; row < k_nodeCount; ++row)
            {
                setRange(levelSetPairs_.nodeContactRanges().host(row), 1, row + 1);
                nodeContact.setGlobalSurfaceNodeIndex(row);
                levelSetPairs_.contacts().add(nodeContact);
            }
            levelSetPairs_.contacts().add(nodeContact);
            spheres_.host(0).setForce({3, 4, 5});
            spheres_.host(0).setTorque({-1, 2, -2});
        }

        void checkClearedLoads() const
        {
            for (int row = 0; row < 2; ++row)
            {
                checkParticle(spheres_.host(row), {}, {});
                checkParticle(levelSets_.host(row), {}, {});
            }
        }

        void checkResponse(int step, bool hasExternalLoad) const
        {
            const Real elapsed = step * k_timeStep;
            // Unit sliding speed comes from sphere spin at the contact point.
            const Vec3 sphereForce{-4, -(4 * elapsed + 2), 0};
            const Vec3 directTorque{-2 * elapsed, 0, -elapsed};
            const auto& sphere = spherePairs_.contacts().host(0);
            require(isNearlyEqual(sphere.force(), sphereForce) && isNearlyEqual(sphere.torque(), directTorque) &&
                    isNearlyEqual(sphere.normalForceMagnitude(), 4) && isNearlyEqual(sphere.normalElasticEnergy(), 1),
                    "linear contact response");
            require(isNearlyEqual(sphere.slidingSpringDeformation(), {0, elapsed, 0}) &&
                    isNearlyEqual(sphere.rollingSpringDeformation(), {0, -0.5 * elapsed, 0}) &&
                    isNearlyEqual(sphere.torsionalSpringDeformation(), {elapsed, 0, 0}) &&
                    isNearlyEqual(sphere.slidingElasticEnergy(), 2 * elapsed * elapsed) &&
                    isNearlyEqual(sphere.rollingElasticEnergy(), 0.5 * elapsed * elapsed) &&
                    isNearlyEqual(sphere.torsionalElasticEnergy(), elapsed * elapsed), "sphere spring history and energies");
            const auto& touching = spherePairs_.contacts().host(1);
            require(touching.force() == Vec3{} && touching.torque() == Vec3{} &&
                    touching.slidingSpringDeformation() == Vec3{} && touching.rollingSpringDeformation() == Vec3{} &&
                    touching.torsionalSpringDeformation() == Vec3{} && touching.normalForceMagnitude() == 0 &&
                    touching.normalElasticEnergy() == 0 && touching.slidingElasticEnergy() == 0 &&
                    touching.rollingElasticEnergy() == 0 && touching.torsionalElasticEnergy() == 0,
                    "zero overlap clears previous contact response");
            require(spherePairs_.contacts().host(2).force() == Vec3{99, 0, 0} &&
                        levelSetPairs_.contacts().host(k_nodeCount).force() == Vec3{99, 0, 0},
                    "inactive contact response changed");

            // E* = 9 and sqrt(R*overlap) = 1/2 give Hertz secant stiffness 6 and normal dashpot sqrt(7.5).
            const Vec3 mixedForce{0, 1.5 - std::sqrt(7.5), 0};
            const auto& mixed = mixedPairs_.contacts().host(0);
            require(isNearlyEqual(mixed.force(), mixedForce) && isNearlyEqual(mixed.normalForceMagnitude(), -mixedForce.y) &&
                    isNearlyEqual(mixed.normalElasticEnergy(), 0.15), "mixed Hertz contact and derived dashpot");

            const Real areaFraction = 1.0 / k_nodeCount;
            const Real nodeNormalForce = 1 + 2 * areaFraction;
            const Vec3 nodeForce{-nodeNormalForce, -elapsed - areaFraction, 0};
            for (int row = 0; row < k_nodeCount; ++row)
            {
                const auto& node = levelSetPairs_.contacts().host(row);
                require(isNearlyEqual(node.force(), nodeForce) && isNearlyEqual(node.normalForceMagnitude(), nodeNormalForce) &&
                        isNearlyEqual(node.normalElasticEnergy(), 0.25) &&
                        isNearlyEqual(node.tangentialSpringDeformation(), {0, elapsed, 0}) &&
                        isNearlyEqual(node.tangentialElasticEnergy(), 0.5 * elapsed * elapsed), "nodal area-weighted response");
            }

            const Vec3 externalForce = hasExternalLoad ? Vec3{3, 4, 5} : Vec3{};
            const Vec3 externalTorque = hasExternalLoad ? Vec3{-1, 2, -2} : Vec3{};
            checkBond(spherePairs_.bonds().host(0), {2, 0, 0}, {}, 0.5, 0, 0, 0);
            require(isNearlyEqual(spherePairs_.bonds().host(0).point(), {1, 0, 0}), "midpoint of the stretched bond");
            checkBond(levelSetPairs_.bonds().host(0), {}, {3, 0, 0}, 0, 0, 0, 3);
            // Rotating the mixed anchors gives shear force -8x before damage, -4x after 50% damage.
            checkBond(mixedPairs_.bonds().host(0), {-4, 0, 0}, {}, 0, 8, 0, 0);
            require(isNearlyEqual(mixedPairs_.bonds().host(0).normal(), Vec3::unitY()), "normal of the rotated bond");
            require(isNearlyEqual(mixedPairs_.bonds().host(0).point(), {0, 1, 0}), "midpoint of the rotated bond");
            checkBond(mixedPairs_.bonds().host(1), {}, {}, 0, 0, 0, 0);
            require(isNearlyEqual(mixedPairs_.bonds().host(1).normal(), Vec3::unitX()),
                    "normal retained after fracture");
            require(isNearlyEqual(mixedPairs_.bonds().host(1).point(), Vec3::zero()), "point retained after fracture");

            checkParticle(spheres_.host(0), externalForce + sphereForce + Vec3{-2, 0, 0},
                          externalTorque + directTorque + Vec3{0, 0, 4 + sphereForce.y});
            checkParticle(spheres_.host(1), mixedForce - sphereForce - Vec3{2, 0, 0},
                          Vec3{-mixedForce.y, 0, sphereForce.y} - directTorque);
            checkParticle(levelSets_.host(0), k_nodeCount * nodeForce + Vec3{4, 0, 0},
                          {3, 0, -12 + k_nodeCount * (nodeForce.y - nodeForce.x)});
            checkParticle(levelSets_.host(1), -mixedForce - k_nodeCount * nodeForce,
                          {mixedForce.y - 3, 0, k_nodeCount * (nodeForce.x + nodeForce.y)});

            Vec3 totalForce{}, totalTorque{};
            for (int row = 0; row < 2; ++row)
            {
                const auto& sphereParticle = spheres_.host(row);
                const auto& levelSetParticle = levelSets_.host(row);
                totalForce += sphereParticle.force() + levelSetParticle.force();
                totalTorque += sphereParticle.torque() + cross(sphereParticle.position(), sphereParticle.force()) +
                               levelSetParticle.torque() + cross(levelSetParticle.position(), levelSetParticle.force());
            }
            require(isNearlyEqual(totalForce, externalForce) && isNearlyEqual(totalTorque, externalTorque),
                    "assembled internal forces and torques must balance about the origin");
        }

    private:
        static void require(bool result, const char* message)
        {
            if (!result)
            {
                throw std::runtime_error(message);
            }
        }

        static void checkBond(
            const Bond& bond,
            const Vec3& force,
            const Vec3& sectionTorque,
            Real axialEnergy,
            Real shearEnergy,
            Real bendingEnergy,
            Real torsionalEnergy)
        {
            require(isNearlyEqual(bond.force(), force) && isNearlyEqual(bond.sectionTorque(), sectionTorque) &&
                    isNearlyEqual(bond.axialElasticEnergy(), axialEnergy) && isNearlyEqual(bond.shearElasticEnergy(), shearEnergy) &&
                    isNearlyEqual(bond.bendingElasticEnergy(), bendingEnergy) && isNearlyEqual(bond.torsionalElasticEnergy(), torsionalEnergy),
                    "bond loads and modal energies at the current particle poses");
        }

        static void setRange(NeighborRange& range, int count, int endOffset)
        {
            range.setCount(count);
            range.setEndOffset(endOffset);
        }

        static void checkParticle(const RigidBody& particle, const Vec3& force, const Vec3& torque)
        {
            if (!isNearlyEqual(particle.force(), force) || !isNearlyEqual(particle.torque(), torque))
            {
                throw std::runtime_error("Incorrect assembled particle force or torque");
            }
        }
    };
} // namespace fundem::test
