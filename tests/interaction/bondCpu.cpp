/// @file bondCpu.cpp
#include "interaction/storage/BondStorage.h"
#include "material/storage/BondMaterialStorage.h"
#include "math/Mat3.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace
{
    using namespace fundem;

    void require(bool success, const char* description)
    {
        if (!success)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }

    bool isCloseTo(Real value, Real expected)
    {
        return std::abs(value - expected) <= 1e-12 * std::abs(expected);
    }

    void checkStiffness(const Bond& bond, Real axial, Real shear, Real bending, Real torsional)
    {
        require(isCloseTo(bond.axialStiffness(), axial) && isCloseTo(bond.shearStiffness(), shear) &&
                isCloseTo(bond.bendingStiffness(), bending) && isCloseTo(bond.torsionalStiffness(), torsional),
                "four undamaged stiffnesses");
    }

    void checkDefaultBond()
    {
        const Bond bond;
        require(!bond.isValid(), "unassigned bond is invalid");
        require(bond.pairType() == Bond::PairType::Unassigned && bond.masterParticleIndex() == -1 &&
                bond.slaveParticleIndex() == -1 && bond.bondMaterialIndex() == -1, "unassigned pair and material");
        require(bond.referenceMidpoint() == Vec3::zero() && bond.referenceNormal() == Vec3::zero() &&
                bond.referenceLength() == 0 && bond.crossSectionArea() == 0, "zero reference geometry");
        require(bond.masterEndpointLocalPosition() == Vec3::zero() && bond.masterEndpointLocalNormal() == Vec3::zero() &&
                bond.masterEndpointLocalTangent1() == Vec3::zero() && bond.masterEndpointLocalTangent2() == Vec3::zero(),
                "zero master endpoint");
        require(bond.slaveEndpointLocalPosition() == Vec3::zero() && bond.slaveEndpointLocalNormal() == Vec3::zero() &&
                bond.slaveEndpointLocalTangent1() == Vec3::zero() && bond.slaveEndpointLocalTangent2() == Vec3::zero(),
                "zero slave endpoint");
        checkStiffness(bond, 0, 0, 0, 0);
        require(bond.force() == Vec3::zero() && bond.sectionTorque() == Vec3::zero(), "zero initial loads");
        require(bond.axialElasticEnergy() == 0 && bond.shearElasticEnergy() == 0 &&
                bond.bendingElasticEnergy() == 0 && bond.torsionalElasticEnergy() == 0, "zero elastic energies");
        require(!bond.hasDamageStarted() && bond.damageFactor() == 0 && bond.onsetEffectiveStress() == 0 &&
                bond.onsetEffectiveDisplacement() == 0 && bond.maximumEffectiveDisplacement() == 0 &&
                bond.failureEffectiveDisplacement() == 0 && bond.mixedModeCriticalEnergyReleaseRate() == 0, "initial undamaged state");
    }

    template <class t_exception = std::invalid_argument, class t_operation>
    void requireRejected(t_operation operation, const char* description)
    {
        try
        {
            operation();
        }
        catch (const t_exception&)
        {
            return;
        }
        require(false, description);
    }

    void checkValidityWithMaterialFirst()
    {
        SphereStorage spheres(2);
        Bond bond;
        bond.setBondMaterialIndexAndCrossSectionArea(BondMaterial{}, 0, 0);
        require(!bond.isValid(), "material without a particle pair");
        bond.setParticlePair(spheres, {}, Vec3::unitX(), 0, 1);
        require(bond.isValid(), "material and bound particle pair");
    }

    void checkSetterArguments()
    {
        const Real infinity = std::numeric_limits<Real>::infinity();
        const Real nan = std::numeric_limits<Real>::quiet_NaN();
        const BondMaterial elasticMaterial;
        Bond bond;
        bond.setBondMaterialIndexAndCrossSectionArea(elasticMaterial, 0, 0);
        bond.setReferenceMidpoint({1, 2, 3});
        bond.setReferenceNormal({0, -4, 0});
        requireRejected([&]
            {
                bond.setBondMaterialIndexAndCrossSectionArea(elasticMaterial, -1, 2);
            },
                        "reject negative material index");
        require(bond.bondMaterialIndex() == 0 && bond.crossSectionArea() == 0,
                "invalid index preserves the material and area");
        requireRejected([&]
            {
                bond.setReferenceMidpoint({0, nan, 0});
            }, "reject nonfinite reference point");
        requireRejected([&]
            {
                bond.setReferenceNormal({});
            }, "reject zero reference normal");
        requireRejected([&]
            {
                bond.setReferenceNormal({infinity, 0, 0});
            }, "reject infinite reference normal");
        require(!bond.isValid() && bond.bondMaterialIndex() == 0 && bond.referenceMidpoint() == Vec3{1, 2, 3} &&
                bond.referenceNormal() == -Vec3::unitY(), "set reference geometry before binding and preserve it on failure");

        bond.setBondMaterialIndexAndCrossSectionArea(elasticMaterial, 0, 2);
        for (const Real badArea : {-1.0, infinity, nan})
        {
            requireRejected([&]
                {
                    bond.setBondMaterialIndexAndCrossSectionArea(elasticMaterial, 1, badArea);
                },
                            "reject negative or nonfinite area");
        }
        BondMaterial fractureMaterial;
        fractureMaterial.setYoungModulus(10);
        fractureMaterial.setFractureEnabled(true);
        requireRejected([&]
            {
                bond.setBondMaterialIndexAndCrossSectionArea(fractureMaterial, 1, 3);
            },
                        "reject invalid fracture material");
        fractureMaterial.setCohesion(3);
        fractureMaterial.setTensileStrength(2);
        requireRejected([&]
            {
                bond.setBondMaterialIndexAndCrossSectionArea(fractureMaterial, 1, 0);
            },
                        "reject zero fracture area");
        require(bond.bondMaterialIndex() == 0 && bond.crossSectionArea() == 2,
                "invalid area or fracture parameters preserve the material and area");
        bond.setBondMaterialIndexAndCrossSectionArea(fractureMaterial, 1, 3);
        require(bond.bondMaterialIndex() == 1 && bond.crossSectionArea() == 3,
                "valid fracture update changes the material and area together");

        bond.setReferenceLength(0);
        bond.setReferenceLength(2);
        for (const Real badLength : {-1.0, infinity, nan})
        {
            requireRejected([&]
                {
                    bond.setReferenceLength(badLength);
                }, "reject negative or nonfinite reference length");
        }
        require(bond.referenceLength() == 2 && bond.crossSectionArea() == 3,
                "failed reference length update preserves length and area");
        bond.setStiffness(1, 2, 3, 4);
        requireRejected([&]
            {
                bond.setStiffness(-1, 0, 0, 0);
            }, "reject negative normal stiffness");
        requireRejected([&]
            {
                bond.setStiffness(0, nan, 0, 0);
            }, "reject nonfinite shear stiffness");
        requireRejected([&]
            {
                bond.setStiffness(0, 0, -1, 0);
            }, "reject negative bending stiffness");
        requireRejected([&]
            {
                bond.setStiffness(0, 0, 0, infinity);
            }, "reject nonfinite torsional stiffness");
        checkStiffness(bond, 1, 2, 3, 4);
    }

    void checkMaterialAndStiffness()
    {
        BondMaterialStorage materials(2);
        materials.host(0).setYoungModulus(60);
        materials.host(0).setPoissonRatio(0);
        materials.host(1).setYoungModulus(120);
        materials.host(1).setPoissonRatio(0.25);

        Bond bond;
        bond.setBondMaterialIndexAndCrossSectionArea(materials.host(0), 0, 5);
        bond.setReferenceLength(3);
        bond.setStiffness(17, 0, 23, 29);
        checkStiffness(bond, 17, 0, 23, 29);
        bond.setBondMaterialIndexAndCrossSectionArea(materials.host(1), 1, bond.crossSectionArea());
        bond.setBeamStiffness(materials, 1, 2);
        require(bond.bondMaterialIndex() == 1 && bond.referenceLength() == 2 && isCloseTo(bond.crossSectionArea(), k_pi),
                "beam material row, reference length and circular area");
        checkStiffness(bond, 60 * k_pi, 45 * k_pi, 15 * k_pi, 12 * k_pi);

        bond.setBondMaterialIndexAndCrossSectionArea(materials.host(0), 0, bond.crossSectionArea());
        bond.setBeamStiffness(materials, 2, 4);
        require(bond.bondMaterialIndex() == 0 && bond.referenceLength() == 4 &&
                isCloseTo(bond.crossSectionArea(), 4 * k_pi), "replace material and circular section");
        checkStiffness(bond, 60 * k_pi, 45 * k_pi, 60 * k_pi, 60 * k_pi);

        Bond unboundBond;
        unboundBond.setReferenceLength(2);
        unboundBond.setStiffness(1, 2, 3, 4);
        unboundBond.setBeamStiffness(materials, 3, 7);
        require(unboundBond.bondMaterialIndex() == -1 && unboundBond.referenceLength() == 2 &&
                unboundBond.crossSectionArea() == 0, "beam setup preserves unbound bond geometry");
        checkStiffness(unboundBond, 1, 2, 3, 4);

        const BondMaterialStorage missingMaterials;
        bond.setBeamStiffness(missingMaterials, 3, 7);
        require(bond.bondMaterialIndex() == 0 && bond.referenceLength() == 4 &&
                isCloseTo(bond.crossSectionArea(), 4 * k_pi), "beam setup preserves section when bound row is missing");
        checkStiffness(bond, 60 * k_pi, 45 * k_pi, 60 * k_pi, 60 * k_pi);

        bond.setStiffness(0, 3, 6, 9);
        checkStiffness(bond, 0, 3, 6, 9);
        require(bond.bondMaterialIndex() == 0 && bond.referenceLength() == 4 &&
                isCloseTo(bond.crossSectionArea(), 4 * k_pi), "manual stiffness preserves material and section");
    }

    void checkBeamArguments()
    {
        BondMaterialStorage materials(1);
        materials.host(0).setYoungModulus(60);
        Bond bond;
        bond.setBondMaterialIndexAndCrossSectionArea(materials.host(0), 0, 1);
        bond.setBeamStiffness(materials, 1, 2);
        const Real infinity = std::numeric_limits<Real>::infinity();
        const Real nan = std::numeric_limits<Real>::quiet_NaN();
        for (const Real badDimension : {0.0, -1.0, infinity, nan})
        {
            requireRejected([&]
                {
                    bond.setBeamStiffness(materials, badDimension, 4);
                }, "reject bad radius");
            requireRejected([&]
                {
                    bond.setBeamStiffness(materials, 2, badDimension);
                }, "reject bad beam length");
        }
        for (const Real badModulus : {0.0, -1.0, infinity, nan})
        {
            materials.host(0).setYoungModulus(badModulus);
            requireRejected([&]
                {
                    bond.setBeamStiffness(materials, 2, 4);
                }, "reject bad Young's modulus");
        }
        materials.host(0).setYoungModulus(60);
        for (const Real badPoissonRatio : {-1.0, 0.5, nan})
        {
            materials.host(0).setPoissonRatio(badPoissonRatio);
            requireRejected([&]
                {
                    bond.setBeamStiffness(materials, 2, 4);
                }, "reject bad Poisson ratio");
        }
        materials.host(0).setPoissonRatio(0);
        require(bond.bondMaterialIndex() == 0 && bond.referenceLength() == 2 && isCloseTo(bond.crossSectionArea(), k_pi),
                "failed beam update preserves previous material and section");
        checkStiffness(bond, 30 * k_pi, 22.5 * k_pi, 7.5 * k_pi, 7.5 * k_pi);
    }

    bool isOrthonormalFrame(const Vec3& normal, const Vec3& tangent1, const Vec3& tangent2)
    {
        return isNearlyEqual(norm(normal), 1) && isNearlyEqual(norm(tangent1), 1) && isNearlyEqual(norm(tangent2), 1) &&
               isNearlyEqual(dot(normal, tangent1), 0) && isNearlyEqual(dot(normal, tangent2), 0) &&
               isNearlyEqual(dot(tangent1, tangent2), 0);
    }

    bool hasSameEndpointDirections(const Bond& first, const Bond& second)
    {
        return first.masterEndpointLocalNormal() == second.masterEndpointLocalNormal() &&
               first.masterEndpointLocalTangent1() == second.masterEndpointLocalTangent1() &&
               first.masterEndpointLocalTangent2() == second.masterEndpointLocalTangent2() &&
               first.slaveEndpointLocalNormal() == second.slaveEndpointLocalNormal() &&
               first.slaveEndpointLocalTangent1() == second.slaveEndpointLocalTangent1() &&
               first.slaveEndpointLocalTangent2() == second.slaveEndpointLocalTangent2();
    }

    void checkEndpointsAndStorage()
    {
        Bond bond;
        SphereStorage spheres(4);
        LevelSetParticleStorage levelSets(4);
        spheres.host(3).setPosition({3, 4, 1});
        spheres.host(3).setOrientation({0.5, 0.5, 0.5, 0.5});
        levelSets.host(3).setPosition({10, -4, 2});
        levelSets.host(3).setOrientation({0, 0, 0, 1});
        bond.setReferenceLength(4);
        bond.setParticlePair(spheres, levelSets, {8, 1, 4}, {0, 3, 0}, 3, 3);
        require(!bond.isValid(), "mixed pair without a material");
        bond.setBondMaterialIndexAndCrossSectionArea(BondMaterial{}, 4, 0);
        require(bond.isValid(), "equal particle indices in separate tables with a material");
        bond.setForce({10, 0, -2});
        bond.setSectionTorque({0, -3, 1});
        bond.setAxialElasticEnergy(11);
        bond.setShearElasticEnergy(13);
        bond.setBendingElasticEnergy(17);
        bond.setTorsionalElasticEnergy(19);

        BondStorage bonds;
        requireRejected([&]
            {
                bonds.add(Bond{});
            }, "reject an unassigned bond in an empty table");
        Bond firstBond;
        firstBond.setParticlePair(spheres, {}, Vec3::unitX(), 0, 1);
        requireRejected([&]
            {
                bonds.add(firstBond);
            }, "reject a bound pair without a material");
        firstBond.setBondMaterialIndexAndCrossSectionArea(BondMaterial{}, 0, 0);
        require(bonds.add(firstBond) == 0, "first valid bond after rejection");
        requireRejected([&]
            {
                bonds.add(Bond{});
            }, "reject an unassigned bond between valid rows");
        require(bonds.size() == 1 && bonds.host(0).pairType() == Bond::PairType::SphereSphere &&
                bonds.add(bond) == 1, "rejection preserves existing bonds and the next row index");
        bonds.host<Bond::DamageStartedField>(1) = true;
        bonds.host<Bond::DamageFactorField>(1) = 0.25;
        bonds.host<Bond::OnsetEffectiveStressField>(1) = 50;
        bonds.host<Bond::OnsetEffectiveDisplacementField>(1) = 0.0625;
        bonds.host<Bond::MaximumEffectiveDisplacementField>(1) = 0.125;
        bonds.host<Bond::FailureEffectiveDisplacementField>(1) = 0.5;
        bonds.host<Bond::MixedModeCriticalEnergyReleaseRateField>(1) = 13;
        bonds.removeAt(0);
        const Bond& stored = bonds.host(0);
        require(bonds.size() == 1 && stored.pairType() == Bond::PairType::SphereLevelSet &&
                stored.masterParticleIndex() == 3 && stored.slaveParticleIndex() == 3 &&
                stored.bondMaterialIndex() == 4, "mixed pair indices in separate particle tables");
        // The master rotation cyclically permutes x, y and z. The slave turns 180 degrees about z.
        require(isNearlyEqual(stored.masterEndpointLocalPosition(), {-1, 3, 5}) &&
                isNearlyEqual(stored.slaveEndpointLocalPosition(), {2, -3, 2}), "rotated body-local anchors");
        const Mat3 masterBodyToWorld{0, 0, 1, 1, 0, 0, 0, 1, 0};
        const Mat3 slaveBodyToWorld = Mat3::diagonal({-1, -1, 1});
        const Vec3 masterWorldNormal = masterBodyToWorld * stored.masterEndpointLocalNormal();
        const Vec3 masterWorldTangent1 = masterBodyToWorld * stored.masterEndpointLocalTangent1();
        const Vec3 masterWorldTangent2 = masterBodyToWorld * stored.masterEndpointLocalTangent2();
        require(isNearlyEqual(masterWorldNormal, -Vec3::unitY()) &&
                isNearlyEqual(slaveBodyToWorld * stored.slaveEndpointLocalNormal(), Vec3::unitY()),
                "opposing endpoint normals");
        require(isNearlyEqual(masterWorldTangent1, slaveBodyToWorld * stored.slaveEndpointLocalTangent1()) &&
                isNearlyEqual(masterWorldTangent2, slaveBodyToWorld * stored.slaveEndpointLocalTangent2()) &&
                isNearlyEqual(cross(masterWorldNormal, masterWorldTangent1), masterWorldTangent2) &&
                isOrthonormalFrame(masterWorldNormal, masterWorldTangent1, masterWorldTangent2),
                "shared orthonormal world tangents");
        require(stored.referenceMidpoint() == Vec3{8, 1, 4} && stored.referenceNormal() == Vec3::unitY(),
                "world reference geometry");
        require(stored.force() == Vec3{10, 0, -2} && stored.sectionTorque() == Vec3{0, -3, 1},
                "force and direct torque");
        require(stored.hasDamageStarted() && stored.damageFactor() == 0.25 &&
                stored.onsetEffectiveStress() == 50 && stored.onsetEffectiveDisplacement() == 0.0625 &&
                stored.maximumEffectiveDisplacement() == 0.125 && stored.failureEffectiveDisplacement() == 0.5 &&
                stored.mixedModeCriticalEnergyReleaseRate() == 13,
                "damage history follows its bond row");
        require(stored.axialElasticEnergy() == 11 && stored.shearElasticEnergy() == 13 &&
                stored.bendingElasticEnergy() == 17 && stored.torsionalElasticEnergy() == 19,
                "four stored elastic energies");
    }

    void checkSameTypePairsAndLengthChanges()
    {
        SphereStorage spheres(2);
        spheres.host(0).setPosition({-3, 0, 4});
        spheres.host(1).setPosition({1, 2, 3});
        Bond bond;
        bond.setParticlePair(spheres, {1, 1, 1}, {2, 0, 0}, 1, 0);
        require(bond.pairType() == Bond::PairType::SphereSphere && bond.masterParticleIndex() == 1 &&
                bond.slaveParticleIndex() == 0, "ordered sphere rows");
        require(isNearlyEqual(bond.masterEndpointLocalPosition(), {0, -1, -2}) &&
                isNearlyEqual(bond.slaveEndpointLocalPosition(), {4, 1, -3}), "coincident anchors at zero length");
        const Bond zeroLengthBond = bond;
        require(isOrthonormalFrame(bond.masterEndpointLocalNormal(), bond.masterEndpointLocalTangent1(),
                               bond.masterEndpointLocalTangent2()) &&
                isOrthonormalFrame(bond.slaveEndpointLocalNormal(), bond.slaveEndpointLocalTangent1(),
                               bond.slaveEndpointLocalTangent2()), "axis-aligned endpoint directions");

        bond.setReferenceLength(4);
        require(isNearlyEqual(bond.masterEndpointLocalPosition(), {2, -1, -2}) &&
                isNearlyEqual(bond.slaveEndpointLocalPosition(), {2, 1, -3}),
                "extend the paired bond about its midpoint");
        BondMaterialStorage materials(1);
        materials.host(0).setYoungModulus(10);
        bond.setBondMaterialIndexAndCrossSectionArea(materials.host(0), 0, 0);
        bond.setBeamStiffness(materials, 1, 2);
        require(isNearlyEqual(bond.masterEndpointLocalPosition(), {1, -1, -2}) &&
                isNearlyEqual(bond.slaveEndpointLocalPosition(), {3, 1, -3}) &&
                hasSameEndpointDirections(bond, zeroLengthBond),
                "shorten a paired beam while preserving both bases");

        LevelSetParticleStorage levelSets(2);
        levelSets.host(0).setPosition({5, -1, 3});
        levelSets.host(1).setPosition({-6, 3, 2});
        const Vec3 midpoint{1, 3, 5};
        const Vec3 tiltedNormal{-4, 0, 0.01};
        const Vec3 unitNormal = tiltedNormal / std::hypot(4.0, 0.01);
        bond.setParticlePair(levelSets, midpoint, tiltedNormal, 0, 1);
        require(bond.pairType() == Bond::PairType::LevelSetLevelSet && bond.masterParticleIndex() == 0 &&
                bond.slaveParticleIndex() == 1 && bond.referenceMidpoint() == midpoint &&
                isNearlyEqual(bond.referenceNormal(), unitNormal), "rebind to ordered level-set rows");
        require(isNearlyEqual(bond.masterEndpointLocalPosition(), midpoint - levelSets.host(0).position() + unitNormal) &&
                isNearlyEqual(bond.slaveEndpointLocalPosition(), midpoint - levelSets.host(1).position() - unitNormal),
                "recompute both anchors on rebind");
        require(isNearlyEqual(bond.masterEndpointLocalNormal(), -unitNormal) &&
                isOrthonormalFrame(bond.masterEndpointLocalNormal(), bond.masterEndpointLocalTangent1(),
                               bond.masterEndpointLocalTangent2()), "nearly axial bond normal");

        const Bond saved = bond;
        const Real infinity = std::numeric_limits<Real>::infinity();
        requireRejected([&]
            {
                bond.setParticlePair(spheres, {}, Vec3::unitZ(), 1, 1);
            }, "reject sphere self-bond");
        requireRejected([&]
            {
                bond.setParticlePair(levelSets, {}, Vec3::unitZ(), 0, 0);
            }, "reject level-set self-bond");
        requireRejected([&]
            {
                bond.setParticlePair(spheres, {}, {}, 0, 1);
            }, "reject zero pair normal");
        spheres.host(0).setOrientation({0, 0, 0, 0});
        requireRejected([&]
            {
                bond.setParticlePair(spheres, {}, Vec3::unitX(), 1, 0);
            }, "reject invalid slave pose");
        requireRejected([&]
            {
                bond.setParticlePair(levelSets, {0, infinity, 0}, Vec3::unitZ(), 1, 0);
            },
                        "reject nonfinite pair point");
        requireRejected([&]
            {
                bond.setParticlePair(spheres, levelSets, {}, {infinity, 0, 0}, 1, 0);
            },
                        "reject nonfinite pair normal");
        for (int badIndex : {-1, 2})
        {
            try
            {
                bond.setParticlePair(spheres, levelSets, {}, Vec3::unitZ(), 1, badIndex);
                require(false, "reject missing slave");
            }
            catch (const std::out_of_range&)
            {
                require(bond.pairType() == saved.pairType() &&
                        bond.masterParticleIndex() == saved.masterParticleIndex() &&
                        bond.slaveParticleIndex() == saved.slaveParticleIndex() &&
                        bond.referenceMidpoint() == saved.referenceMidpoint() &&
                        bond.referenceNormal() == saved.referenceNormal() &&
                        bond.masterEndpointLocalPosition() == saved.masterEndpointLocalPosition() &&
                        bond.slaveEndpointLocalPosition() == saved.slaveEndpointLocalPosition() &&
                        hasSameEndpointDirections(bond, saved),
                        "failed rebind preserves the existing pair and its geometry");
            }
        }
    }
}

int main()
{
    checkDefaultBond();
    checkValidityWithMaterialFirst();
    checkSetterArguments();
    checkBeamArguments();
    checkMaterialAndStiffness();
    checkEndpointsAndStorage();
    checkSameTypePairsAndLengthChanges();
}
