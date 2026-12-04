/// @file BondFunctionCases.h
#pragma once

#include "execution/cpu/interactionForceAssembly.h"
#include "interaction/types/Bond.h"
#include "material/types/BondMaterial.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>

namespace fundem::test
{
    inline void checkBondValue(Real actual, Real expected, const char* label)
    {
        if (!isFinite(actual) || std::abs(actual - expected) > 1e-11 * (1 + std::abs(expected)))
        {
            std::fprintf(stderr, "%s: expected %.17g, got %.17g\n", label, expected, actual);
            std::exit(EXIT_FAILURE);
        }
    }

    inline void checkBondValue(const Vec3& actual, const Vec3& expected, const char* label)
    {
        checkBondValue(actual.x, expected.x, label);
        checkBondValue(actual.y, expected.y, label);
        checkBondValue(actual.z, expected.z, label);
    }

    inline void checkBondReactions(const Bond& bond, const RigidBody& master, const RigidBody& slave)
    {
        checkBondValue(master.force(), bond.force(), "assembled master force");
        checkBondValue(slave.force(), -bond.force(), "assembled slave force");
        const Vec3 pairTorque = master.torque() + slave.torque() +
                                cross(master.position() - slave.position(), master.force());
        checkBondValue(pairTorque, {}, "total internal torque about the slave centre");
    }

    inline void evaluateBondOnCpu(
        Vec3& masterTorqueAboutCenter,
        Vec3& slaveTorqueAboutCenter,
        Bond& bond,
        const Sphere& master,
        const LevelSetParticle& slave,
        const BondMaterial& material)
    {
        SphereStorage spheres(2);
        LevelSetParticleStorage levelSets(3);
        BondMaterialStorage bondMaterials(2);
        SphereRelatedInteractionStorage batch;
        spheres.host(1) = master;
        levelSets.host(2) = slave;
        bondMaterials.host(1) = material;
        batch.bonds().add(bond);
        launchAssembleInteractionForces(spheres, levelSets, batch, ParticleMaterialStorage{}, LinearContactMaterialStorage{},
                                        bondMaterials, 0);
        bond = batch.bonds().host(0);
        masterTorqueAboutCenter = spheres.host(1).torque();
        slaveTorqueAboutCenter = levelSets.host(2).torque();
        checkBondReactions(bond, spheres.host(1), levelSets.host(2));
    }

    inline void setUpBondCase(
        Bond& bond,
        Sphere& master,
        LevelSetParticle& slave,
        BondMaterial& material,
        const Vec3& centerOffset = Vec3::zero())
    {
        bond = {};
        master = {};
        slave = {};
        material = {};
        SphereStorage spheres(2);
        LevelSetParticleStorage levelSets(3);
        master.setPosition(centerOffset + Vec3::unitX());
        slave.setPosition(centerOffset - Vec3::unitX());
        spheres.host(1) = master;
        levelSets.host(2) = slave;
        bond.setReferenceLength(2);
        bond.setParticlePair(spheres, levelSets, Vec3::zero(), Vec3::unitX(), 1, 2);
        bond.setStiffness(8, 3, 5, 4);
        material.setYoungModulus(8);
        material.setTensileStrength(2);
        material.setCohesion(10);
        material.setModeICriticalEnergy(1);
        material.setModeIICriticalEnergy(4);
        material.setModeMixityExponent(2);
        bond.setBondMaterialIndexAndCrossSectionArea(material, 1, 1);
    }

    inline void checkBondEnergies(const Bond& bond, Real axial, Real shear, Real bending, Real torsion)
    {
        checkBondValue(bond.axialElasticEnergy(), axial, "axial energy");
        checkBondValue(bond.shearElasticEnergy(), shear, "shear energy");
        checkBondValue(bond.bendingElasticEnergy(), bending, "bending energy");
        checkBondValue(bond.torsionalElasticEnergy(), torsion, "torsional energy");
    }

    inline void checkUnloadedBond(
        const Bond& bond,
        const Vec3& masterTorqueAboutCenter,
        const Vec3& slaveTorqueAboutCenter)
    {
        checkBondValue(bond.force(), {}, "unloaded force");
        checkBondValue(bond.sectionTorque(), {}, "unloaded bond torque");
        checkBondValue(masterTorqueAboutCenter, {}, "unloaded master torque");
        checkBondValue(slaveTorqueAboutCenter, {}, "unloaded slave torque");
        checkBondEnergies(bond, 0, 0, 0, 0);
    }

    template <class t_bondEvaluator>
    void checkBondElasticResponse(const t_bondEvaluator& evaluateBond)
    {
        Bond bond;
        Sphere master;
        LevelSetParticle slave;
        BondMaterial material;
        Vec3 masterTorqueAboutCenter, slaveTorqueAboutCenter;
        setUpBondCase(bond, master, slave, material);
        const auto evaluate = [&]
        {
            evaluateBond(masterTorqueAboutCenter, slaveTorqueAboutCenter, bond, master, slave, material);
        };
        evaluate();
        checkUnloadedBond(bond, masterTorqueAboutCenter, slaveTorqueAboutCenter);

        const Quaternion rotation = Quaternion::fromUnitAxisAngle(Vec3::unitY(), 0.8);
        const Vec3 translation{7, -4, 3};
        master.setOrientation(rotation);
        slave.setOrientation(rotation);
        master.setPosition(translation + rotateUnit(rotation, Vec3::unitX()));
        slave.setPosition(translation - rotateUnit(rotation, Vec3::unitX()));
        evaluate();
        checkUnloadedBond(bond, masterTorqueAboutCenter, slaveTorqueAboutCenter);

        setUpBondCase(bond, master, slave, material);
        master.setPosition({1.5, 0, 0});
        evaluate();
        checkBondValue(bond.force(), {-4, 0, 0}, "elastic restoring tension above material strength");
        checkBondValue(bond.hasDamageStarted(), false, "fracture disabled");
        checkBondEnergies(bond, 1, 0, 0, 0);

        // The endpoints remain two metres apart, but their separation turns from +x to +y.
        master.setPosition({-1, 2, 0});
        evaluate();
        checkBondValue(bond.force(), {6, 0, 0}, "transverse endpoint force");
        checkBondValue(bond.sectionTorque(), {}, "direct section torque in shear");
        checkBondValue(masterTorqueAboutCenter, {0, 0, 6}, "master torque about centre");
        checkBondValue(slaveTorqueAboutCenter, {0, 0, 6}, "slave torque about centre");
        checkBondEnergies(bond, 0, 12, 0, 0);

        // Shift both centres away from the section. Axial force now also produces a lever-arm torque.
        setUpBondCase(bond, master, slave, material, Vec3::unitY());
        master.setPosition({1.5, 1, 0});
        evaluate();
        checkBondValue(bond.force(), {-4, 0, 0}, "off-centre tension");
        checkBondValue(bond.sectionTorque(), {}, "section torque under off-centre tension");
        checkBondValue(masterTorqueAboutCenter, {0, 0, -4}, "master force lever arm");
        checkBondValue(slaveTorqueAboutCenter, {0, 0, 4}, "slave force lever arm");

        setUpBondCase(bond, master, slave, material);
        bond.setStiffness(8, 0, 5, 0);
        master.setOrientation(Quaternion::fromUnitAxisAngle(Vec3::unitZ(), k_pi / 4));
        slave.setOrientation(Quaternion::fromUnitAxisAngle(Vec3::unitZ(), -k_pi / 4));
        evaluate();
        checkBondValue(bond.force(), {}, "pure bending force");
        checkBondValue(bond.sectionTorque(), {0, 0, -5}, "restoring bending torque");
        checkBondEnergies(bond, 0, 0, 5, 0);

        setUpBondCase(bond, master, slave, material);
        master.setOrientation(Quaternion::fromUnitAxisAngle(Vec3::unitX(), k_halfPi));
        evaluate();
        checkBondValue(bond.force(), {}, "pure twist force");
        checkBondValue(bond.sectionTorque(), {-4, 0, 0}, "restoring torsional torque");
        checkBondEnergies(bond, 0, 0, 0, 4);
    }

    template <class t_bondEvaluator>
    void checkBondStepEndOnset(const t_bondEvaluator& evaluateBond)
    {
        for (bool stopAtStrength : {false, true})
        {
            Bond bond;
            Sphere master;
            LevelSetParticle slave;
            BondMaterial material;
            Vec3 masterTorque, slaveTorque;
            setUpBondCase(bond, master, slave, material);
            material.setFractureEnabled(true);
            material.setStiffnessSofteningEnabled(true);
            if (stopAtStrength)
            {
                master.setPosition({1.25, 0, 0});
                evaluateBond(masterTorque, slaveTorque, bond, master, slave, material);
            }
            master.setPosition({1.5, 0, 0});
            evaluateBond(masterTorque, slaveTorque, bond, master, slave, material);
            checkBondValue(bond.hasDamageStarted(), true, "step-end strength reached");
            checkBondValue(bond.maximumEffectiveDisplacement(), 0.5, "maximum extension after loading");
            if (stopAtStrength)
            {
                checkBondValue(bond.onsetEffectiveStress(), 2, "threshold step onset stress");
                checkBondValue(bond.onsetEffectiveDisplacement(), 0.25, "threshold step onset extension");
                checkBondValue(bond.failureEffectiveDisplacement(), 1, "threshold step failure extension");
                checkBondValue(bond.damageFactor(), 2.0 / 3, "two-step loading damage");
                checkBondValue(bond.force(), {-4.0 / 3, 0, 0}, "two-step loading force");
            }
            else
            {
                checkBondValue(bond.onsetEffectiveStress(), 4, "single-step onset stress");
                checkBondValue(bond.onsetEffectiveDisplacement(), 0.5, "single-step onset extension");
                checkBondValue(bond.failureEffectiveDisplacement(), 0.5, "single-step failure extension");
                checkBondValue(bond.damageFactor(), 1, "single-step rupture");
                checkUnloadedBond(bond, masterTorque, slaveTorque);
            }
        }
    }

    template <class t_bondEvaluator>
    void checkBondFractureResponse(const t_bondEvaluator& evaluateBond)
    {
        Bond bond;
        Sphere master;
        LevelSetParticle slave;
        BondMaterial material;
        Vec3 masterTorqueAboutCenter, slaveTorqueAboutCenter;
        setUpBondCase(bond, master, slave, material);
        const auto evaluate = [&]
        {
            evaluateBond(masterTorqueAboutCenter, slaveTorqueAboutCenter, bond, master, slave, material);
        };
        const auto expectRejected = [&](Real crossSectionArea, const char* description)
        {
            try
            {
                bond.setBondMaterialIndexAndCrossSectionArea(material, 1, crossSectionArea);
            }
            catch (const std::invalid_argument&)
            {
                return;
            }
            checkBondValue(false, true, description);
        };
        bond.setBondMaterialIndexAndCrossSectionArea(material, 1, 0);
        evaluate();
        checkUnloadedBond(bond, masterTorqueAboutCenter, slaveTorqueAboutCenter);
        material.setFractureEnabled(true);
        expectRejected(0, "reject fracture with zero cross-sectional area");
        material.setStiffnessSofteningEnabled(true);
        material.setTensileStrength(0);
        expectRejected(1, "reject softening with zero tensile strength before damage starts");
        checkBondValue(bond.crossSectionArea(), 0, "rejected material binding preserves the area");
        checkBondValue(bond.damageFactor(), 0, "rejected fracture input preserves the bond");
        material.setTensileStrength(2);
        material.setStiffnessSofteningEnabled(false);
        bond.setBondMaterialIndexAndCrossSectionArea(material, 1, 1);

        master.setPosition({1.25, 0, 0});
        evaluate();
        checkBondValue(bond.force(), {-2, 0, 0}, "brittle threshold equality");
        master.setPosition({1.5, 0, 0});
        evaluate();
        checkUnloadedBond(bond, masterTorqueAboutCenter, slaveTorqueAboutCenter);
        checkBondValue(bond.damageFactor(), 1, "brittle failure");
        checkBondValue(bond.hasDamageStarted(), true, "brittle initiation");

        setUpBondCase(bond, master, slave, material);
        material.setFractureEnabled(true);
        material.setStiffnessSofteningEnabled(true);
        master.setPosition({1.25, 0, 0});
        evaluate();
        checkBondValue(bond.hasDamageStarted(), true, "softening initiation");
        checkBondValue(bond.onsetEffectiveStress(), 2, "onset stress");
        checkBondValue(bond.onsetEffectiveDisplacement(), 0.25, "onset displacement");
        checkBondValue(bond.mixedModeCriticalEnergyReleaseRate(), 1, "opening toughness");
        checkBondValue(bond.failureEffectiveDisplacement(), 1, "failure displacement");

        master.setPosition({1.5, 0, 0});
        evaluate();
        checkBondValue(bond.damageFactor(), 2.0 / 3, "loading damage");
        checkBondValue(bond.force(), {-4.0 / 3, 0, 0}, "softened tensile force");
        checkBondEnergies(bond, 1.0 / 3, 0, 0, 0);
        master.setPosition({0.75, 0, 0});
        evaluate();
        checkBondValue(bond.damageFactor(), 2.0 / 3, "unloading damage");
        checkBondValue(bond.maximumEffectiveDisplacement(), 0.5, "maximum opening after compression");
        checkBondValue(bond.force(), {2, 0, 0}, "compression after partial damage");
        checkBondEnergies(bond, 0.25, 0, 0, 0);
        master.setPosition({1.25, 0, 0});
        evaluate();
        checkBondValue(bond.force(), {-2.0 / 3, 0, 0}, "reloading below prior maximum");

        master.setPosition({2, 0, 0});
        evaluate();
        checkUnloadedBond(bond, masterTorqueAboutCenter, slaveTorqueAboutCenter);
        checkBondValue(bond.damageFactor(), 1, "softening reaches rupture");
        master.setPosition({0.75, 0, 0});
        material.setFractureEnabled(false);
        bond.setForce({1, 2, 3});
        bond.setBendingElasticEnergy(7);
        masterTorqueAboutCenter = Vec3::unitX();
        slaveTorqueAboutCenter = Vec3::unitY();
        evaluate();
        checkUnloadedBond(bond, masterTorqueAboutCenter, slaveTorqueAboutCenter);
        checkBondValue(bond.damageFactor(), 1, "failed bond stays broken");

        // Keep a subcritical torsion preload while applying axial tension in one increment.
        setUpBondCase(bond, master, slave, material);
        material.setFractureEnabled(true);
        material.setStiffnessSofteningEnabled(true);
        material.setModeICriticalEnergy(10);
        material.setModeIICriticalEnergy(40);
        const Real torsionalShearStress = 8 * std::sqrt(k_pi);
        material.setCohesion(torsionalShearStress / 0.6);
        master.setOrientation(Quaternion::fromUnitAxisAngle(Vec3::unitX(), k_halfPi));
        evaluate();
        checkBondValue(bond.hasDamageStarted(), false, "torsion preload is below strength");
        master.setPosition({1.25, 0, 0});
        evaluate();
        // At this step end, the 0.25 m extension stores 0.25 J and the twist stores 4 J.
        const Real modeIIFraction = 4.0 / 4.25;
        const Real mixedToughness = 10 + 30 * modeIIFraction * modeIIFraction;
        checkBondValue(bond.hasDamageStarted(), true, "mixed loading initiates damage");
        checkBondValue(bond.onsetEffectiveStress(), std::hypot(2.0, torsionalShearStress), "mixed step-end onset stress");
        checkBondValue(bond.onsetEffectiveDisplacement(), std::hypot(0.25, 8.0 / torsionalShearStress),
                       "mixed step-end onset displacement");
        checkBondValue(bond.mixedModeCriticalEnergyReleaseRate(), mixedToughness, "mixed step-end toughness");
        master.setOrientation(Quaternion::identity());
        evaluate();
        checkBondValue(bond.mixedModeCriticalEnergyReleaseRate(), mixedToughness, "toughness remains fixed after unloading");

        setUpBondCase(bond, master, slave, material);
        material.setFractureEnabled(true);
        material.setStiffnessSofteningEnabled(true);
        material.setModeICriticalEnergy(0);
        material.setModeIICriticalEnergy(0);
        master.setPosition({1.25, 0, 0});
        evaluate();
        checkBondValue(bond.hasDamageStarted(), true, "zero fracture energy at strength");
        checkBondValue(bond.damageFactor(), 1, "zero fracture energy gives immediate rupture");
        checkUnloadedBond(bond, masterTorqueAboutCenter, slaveTorqueAboutCenter);
    }
} // namespace fundem::test
