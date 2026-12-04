/// @file particleCpu.cpp
#include "data/DeviceLayout.h"
#include "geometry/storage/GeometryStorage.h"
#include "geometry/types/GeometryInput.h"
#include "geometry/types/SignedDistance.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "math/Constants.h"
#include "math/Mat3.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"
#include "particle/types/LevelSetParticle.h"
#include "particle/types/PointMass.h"
#include "particle/types/RigidBody.h"
#include "particle/types/Sphere.h"

#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace
{
    using namespace fundem;

    static_assert(std::is_convertible_v<LevelSetParticle*, RigidBody*>);
    static_assert(std::is_convertible_v<Sphere*, RigidBody*>);
    static_assert(std::is_convertible_v<RigidBody*, PointMass*>);
    using Translation = DeviceLayout<PointMass::PositionField, PointMass::VelocityField,
                                     PointMass::ForceField, PointMass::InverseMassField>;
    using RigidState = Translation::Append<RigidBody::OrientationField, RigidBody::AngularVelocityField,
                                           RigidBody::TorqueField, RigidBody::InertiaTensorField,
                                           RigidBody::InverseInertiaTensorField>;
    using SphereState = RigidState::Append<Sphere::RadiusField, Sphere::ParticleMaterialIndexField>;
    using LevelSetState = RigidState::Append<LevelSetParticle::GeometryIndexField, LevelSetParticle::ParticleMaterialIndexField>;
    static_assert(std::is_same_v<LevelSetParticle::Layout, LevelSetState>);
    static_assert(std::is_same_v<PointMass::Layout, Translation>);
    static_assert(std::is_same_v<RigidBody::Layout, RigidState>);
    static_assert(std::is_same_v<Sphere::Layout, SphereState>);

    void require(bool success, const char* description)
    {
        if (!success)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }

    // A field download can replace one member independently of the setters.
    template <class t_field, class t_body, class t_fieldValue>
    bool isValidWithField(const t_body& body, const t_fieldValue& fieldValue)
    {
        t_body modifiedBody = body;
        modifiedBody.*t_field::k_member = fieldValue;
        return modifiedBody.isValid();
    }

    template <class t_operation>
    void requireMissingRow(const t_operation& operation)
    {
        try
        {
            operation();
        }
        catch (const std::out_of_range&)
        {
            return;
        }
        require(false, "storage reports a missing row");
    }

    template <class t_storage, class t_particle>
    void checkParticleAdd(const t_particle& particle)
    {
        t_storage storage;
        require(storage.add(particle) == 0, "valid particle receives row zero");
        const auto requireRejected = [&](const t_particle& invalidParticle)
        {
            try
            {
                storage.add(invalidParticle);
            }
            catch (const std::invalid_argument&)
            {
                require(storage.size() == 1 && storage.host(0).isValid() &&
                        storage.host(0).particleMaterialIndex() == particle.particleMaterialIndex(),
                        "rejected particle preserves existing rows");
                return;
            }
            require(false, "invalid particle must be rejected");
        };
        requireRejected(t_particle{});
        t_particle invalidMotion = particle;
        invalidMotion.setVelocity({std::numeric_limits<Real>::quiet_NaN(), 0, 0});
        requireRejected(invalidMotion);
        require(storage.add(particle) == 1 && storage.size() == 2, "rejected particles consume no row indices");
    }

    void checkLevelSetParticle()
    {
        LevelSetParticle particle;
        require(particle.geometryIndex() == -1 && particle.particleMaterialIndex() == -1 && !particle.isValid(),
                "unassigned level-set particle");

        GeometryStorage geometries;
        GeometryInput geometryInput;
        geometryInput.setGrid({}, {2, 3, 4}, 0.25);
        geometryInput.setSignedDistances(std::vector<SignedDistance>(24));
        const int fixedIndex = geometries.add(geometryInput);
        const Mat3 unitDensityInertiaTensor{4, 1, 0, 1, 5, 0, 0, 0, 6};
        geometryInput.setVolume(0.25);
        geometryInput.setUnitDensityInertiaTensor(unitDensityInertiaTensor);
        const int movingIndex = geometries.add(geometryInput);
        geometryInput.setVolume(0.5);
        geometryInput.setUnitDensityInertiaTensor(unitDensityInertiaTensor * 3);
        const int secondMovingIndex = geometries.add(geometryInput);

        ParticleMaterialStorage particleMaterials(3);
        particleMaterials.host(0).setDensity(8);
        particleMaterials.host(0).setYoungModulus(1.0e9);
        particleMaterials.host(1).setDensity(4);
        particleMaterials.host(1).setYoungModulus(1.0e9);
        particleMaterials.host(2).setDensity(8);

        particle.setGeometryAndParticleMaterialIndices(geometries, particleMaterials, movingIndex, 0);
        require(particle.isValid() &&
                particle.geometryIndex() == movingIndex && particle.particleMaterialIndex() == 0 && particle.inverseMass() == 0.5 &&
                particle.inertiaTensor() == unitDensityInertiaTensor * 8 &&
                isNearlyEqual(particle.inertiaTensor() * particle.inverseInertiaTensor(), Mat3::identity()),
                "bind both rows and scale volume and the full centroidal inertia tensor by density");
        checkParticleAdd<LevelSetParticleStorage>(particle);
        require(!isValidWithField<LevelSetParticle::OrientationField>(particle, Quaternion::zero()) &&
                !isValidWithField<LevelSetParticle::GeometryIndexField>(particle, -1) &&
                !isValidWithField<LevelSetParticle::ParticleMaterialIndexField>(particle, -1),
                "level-set validity includes rigid-body state and both indices");
        particle.setGeometryAndParticleMaterialIndices(geometries, particleMaterials, particle.geometryIndex(), 1);
        require(particle.particleMaterialIndex() == 1 && particle.inverseMass() == 1 &&
                particle.inertiaTensor() == unitDensityInertiaTensor * 4, "change particle material on the same shape");
        particle.setGeometryAndParticleMaterialIndices(geometries, particleMaterials, secondMovingIndex, particle.particleMaterialIndex());
        require(particle.geometryIndex() == secondMovingIndex && particle.inverseMass() == 0.5 &&
                particle.inertiaTensor() == unitDensityInertiaTensor * 12, "change shape with the same particle material");

        requireMissingRow([&]
            {
                particle.setGeometryAndParticleMaterialIndices(geometries, particleMaterials, -1, 0);
            });
        requireMissingRow([&]
            {
                particle.setGeometryAndParticleMaterialIndices(geometries, particleMaterials, movingIndex, -1);
            });
        particle.setGeometryAndParticleMaterialIndices(geometries, particleMaterials, movingIndex, 2);
        require(!particleMaterials.host(2).isValid() && particle.particleMaterialIndex() == 2 && particle.inverseMass() == 0.5 &&
                particle.isValid(), "binding uses density from the selected row");

        particle.setGeometryAndParticleMaterialIndices(geometries, particleMaterials, fixedIndex, 0);
        require(particle.isValid() &&
                particle.geometryIndex() == fixedIndex && particle.particleMaterialIndex() == 0 && particle.inverseMass() == 0 &&
                particle.inertiaTensor() == Mat3::zero() && particle.inverseInertiaTensor() == Mat3::zero(),
                "rebinding to a fixed shape clears the moving body's mass and tensors");
    }
}

int main()
{
    using namespace fundem;
    checkLevelSetParticle();
    const Real infinity = std::numeric_limits<Real>::infinity();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    PointMass pointMass;
    require(pointMass.isValid(), "default infinite point mass");
    require(!isValidWithField<PointMass::PositionField>(pointMass, Vec3{0, infinity, 0}) &&
            !isValidWithField<PointMass::VelocityField>(pointMass, Vec3{0, 0, nan}) &&
            !isValidWithField<PointMass::ForceField>(pointMass, Vec3{-infinity, 0, 0}), "finite translational state");
    require(!isValidWithField<PointMass::InverseMassField>(pointMass, Real{-1}) &&
            !isValidWithField<PointMass::InverseMassField>(pointMass, infinity) &&
            !isValidWithField<PointMass::InverseMassField>(pointMass, nan), "finite nonnegative inverse mass");
    require(pointMass.position() == Vec3::zero() && pointMass.velocity() == Vec3::zero() &&
            pointMass.force() == Vec3::zero() && pointMass.inverseMass() == 0, "point mass initial state");
    pointMass.setPosition({1, 2, 3});
    pointMass.setVelocity({4, 5, 6});
    pointMass.setForce(Vec3::unitX());
    pointMass.addForce(Vec3::unitZ());
    require(pointMass.position() == Vec3{1, 2, 3} && pointMass.velocity() == Vec3{4, 5, 6} &&
            pointMass.force() == Vec3{1, 0, 1}, "point kinematics and force");
    pointMass.setMass(4);
    require(pointMass.isValid() && pointMass.inverseMass() == 0.25, "finite mass");
    for (Real zeroMass : {0.0, -0.0})
    {
        std::feclearexcept(FE_DIVBYZERO | FE_INVALID);
        pointMass.setMass(zeroMass);
        require(std::fetestexcept(FE_DIVBYZERO | FE_INVALID) == 0 && !pointMass.isValid() &&
                pointMass.inverseMass() == std::copysign(infinity, zeroMass), "zero mass stores its invalid reciprocal without division");
    }
    pointMass.setMass(-1);
    require(pointMass.inverseMass() == -1 && !pointMass.isValid(), "negative mass reaches the stored reciprocal");

    RigidBody rigidBody;
    require(rigidBody.orientation() == Quaternion::identity() && rigidBody.angularVelocity() == Vec3::zero() &&
            rigidBody.torque() == Vec3::zero() && rigidBody.inertiaTensor() == Mat3::zero() &&
            rigidBody.inverseInertiaTensor() == Mat3::zero(), "rigid body initial state");
    require(rigidBody.isValid() &&
            !isValidWithField<RigidBody::InertiaTensorField>(rigidBody, Mat3::identity()) &&
            !isValidWithField<RigidBody::InverseInertiaTensorField>(rigidBody, Mat3::identity()),
            "infinite rigid body requires two zero tensors");
    require(!isValidWithField<RigidBody::OrientationField>(rigidBody, Quaternion{2, 0, 0, 0}) &&
            !isValidWithField<RigidBody::OrientationField>(rigidBody, Quaternion{0, nan, 0, 0}) &&
            !isValidWithField<RigidBody::AngularVelocityField>(rigidBody, Vec3{infinity, 0, 0}) &&
            !isValidWithField<RigidBody::TorqueField>(rigidBody, Vec3{0, 0, nan}), "valid rotational state");
    const Mat3 inertiaTensor{4, 1, 0, 1, 5, 0, 0, 0, 6};
    rigidBody.setMassAndInertia(inertiaTensor, 3);
    require(rigidBody.isValid() &&
            isNearlyEqual(rigidBody.inverseMass(), 1.0 / 3) &&
            rigidBody.inertiaTensor() == inertiaTensor &&
            isNearlyEqual(rigidBody.inertiaTensor() * rigidBody.inverseInertiaTensor(), Mat3::identity()),
            "body-frame inertia and its inverse");
    RigidBody corruptedBody = rigidBody;
    const Mat3 indefiniteTensor = Mat3::diagonal({-1, 1, 1});
    corruptedBody.*RigidBody::InertiaTensorField::k_member = indefiniteTensor;
    corruptedBody.*RigidBody::InverseInertiaTensorField::k_member = indefiniteTensor;
    require(!corruptedBody.isValid(), "reject an indefinite inertia tensor even with its correct inverse");
    require(!isValidWithField<RigidBody::InverseInertiaTensorField>(rigidBody, Mat3::diagonal({1, nan, 1})),
            "reject nonfinite stored inverse inertia");

    const Real inertiaScales[] = {1.0e-12, 1.0e2};
    for (const Real inertiaScale : inertiaScales)
    {
        RigidBody scaledBody;
        scaledBody.setMassAndInertia(inertiaTensor * inertiaScale, 1);
        require(scaledBody.isValid(), "accept a matching inverse at either inertia scale");
        const Mat3 mismatchedInverse = scaledBody.inverseInertiaTensor() * 2;
        require(!isValidWithField<RigidBody::InverseInertiaTensorField>(scaledBody, mismatchedInverse),
                "reject a wrongly scaled inverse at either inertia scale");
    }
    const Mat3 asymmetricInertiaTensor{4, 1, 0, 0, 5, 0, 0, 0, 6};
    rigidBody.setMassAndInertia(asymmetricInertiaTensor, 7);
    require(rigidBody.inertiaTensor() == asymmetricInertiaTensor && isNearlyEqual(rigidBody.inverseMass(), 1.0 / 7) &&
            isNearlyEqual(rigidBody.inertiaTensor() * rigidBody.inverseInertiaTensor(), Mat3::identity()) &&
            !rigidBody.isValid(), "store the asymmetric tensor and its inverse");
    rigidBody.setMassAndInertia(Mat3::zero(), 7);
    require(rigidBody.inertiaTensor() == Mat3::zero() && rigidBody.inverseInertiaTensor() == Mat3::zero() &&
            !rigidBody.isValid(), "singular tensor replaces the previous inverse");
    rigidBody.setOrientation({0, 0, 2, 0});
    require(rigidBody.orientation() == Quaternion{0, 0, 1, 0}, "normalize orientation");
    rigidBody.setOrientation(Quaternion::zero());
    require(rigidBody.orientation() == Quaternion::zero(), "store orientation that cannot be normalized");
    rigidBody.setTorque(Vec3::unitY());
    rigidBody.addTorque(Vec3::unitX());
    require(rigidBody.torque() == Vec3{1, 1, 0}, "accumulate torque");
    rigidBody.setInfiniteMass();
    require(rigidBody.inverseMass() == 0 && rigidBody.inertiaTensor() == Mat3::zero() &&
            rigidBody.inverseInertiaTensor() == Mat3::zero(), "infinite rigid body");

    ParticleMaterialStorage particleMaterials(3);
    particleMaterials.host(0).setDensity(6);
    particleMaterials.host(0).setYoungModulus(1.0e9);
    particleMaterials.host(1).setDensity(12);
    particleMaterials.host(1).setYoungModulus(1.0e9);
    particleMaterials.host(2).setDensity(36);
    Sphere sphere;
    require(sphere.radius() == 0 && sphere.particleMaterialIndex() == -1 && !sphere.isValid(), "default unassigned sphere");
    // A radius of 0.5 m at 6 kg/m^3 gives mass pi kg and inertia pi/10 kg m^2.
    sphere.setRadiusAndParticleMaterialIndex(particleMaterials, 0.5, 0);
    require(sphere.particleMaterialIndex() == 0 && sphere.isValid(), "bind sphere radius and particle material together");
    require(!isValidWithField<Sphere::ParticleMaterialIndexField>(sphere, -1), "negative stored particle material index");
    require(!isValidWithField<Sphere::RadiusField>(sphere, Real{0}) &&
            !isValidWithField<Sphere::RadiusField>(sphere, Real{-1}) &&
            !isValidWithField<Sphere::RadiusField>(sphere, infinity) &&
            !isValidWithField<Sphere::RadiusField>(sphere, nan), "finite positive sphere radius");
    require(!isValidWithField<Sphere::VelocityField>(sphere, Vec3{0, nan, 0}) &&
            !isValidWithField<Sphere::TorqueField>(sphere, Vec3{infinity, 0, 0}), "sphere checks inherited state");
    Sphere fixedSphere = sphere;
    fixedSphere.setInfiniteMass();
    require(fixedSphere.isValid(), "positive-radius sphere with infinite mass");
    checkParticleAdd<SphereStorage>(fixedSphere);
    require(sphere.radius() == 0.5 && isNearlyEqual(sphere.inverseMass(), 1 / k_pi) &&
            isNearlyEqual(sphere.inertiaTensor(), Mat3::identity() * (k_pi / 10)) &&
            isNearlyEqual(sphere.inverseInertiaTensor(), Mat3::identity() * (10 / k_pi)), "sphere mass and inertia");
    const Sphere initialSphere = sphere;
    requireMissingRow([&]
        {
            sphere.setRadiusAndParticleMaterialIndex(particleMaterials, 1, -1);
        });
    requireMissingRow([&]
        {
            sphere.setRadiusAndParticleMaterialIndex(particleMaterials, 1, 3);
        });
    sphere.setRadiusAndParticleMaterialIndex(particleMaterials, 0.5, 2);
    require(!particleMaterials.host(2).isValid() && sphere.particleMaterialIndex() == 2 &&
            isNearlyEqual(sphere.inverseMass() * 6, initialSphere.inverseMass()) && sphere.isValid(),
            "sphere reads density independently of particle material validation");
    sphere.setRadiusAndParticleMaterialIndex(particleMaterials, -0.5, 1);
    require(sphere.radius() == -0.5 && sphere.particleMaterialIndex() == 1 && !sphere.isValid(), "store negative radius");
    sphere.setRadiusAndParticleMaterialIndex(particleMaterials, nan, 1);
    require(!isFinite(sphere.radius()) && !sphere.isValid(), "store nonfinite radius");
    sphere.setRadiusAndParticleMaterialIndex(particleMaterials, 1, 0);
    require(isNearlyEqual(sphere.inverseMass() * 8, initialSphere.inverseMass()) &&
            isNearlyEqual(sphere.inertiaTensor(), initialSphere.inertiaTensor() * 32), "recompute radius-dependent state");
    sphere.setRadiusAndParticleMaterialIndex(particleMaterials, 0.5, 1);
    require(sphere.particleMaterialIndex() == 1 &&
            isNearlyEqual(sphere.inverseMass() * 2, initialSphere.inverseMass()) &&
            isNearlyEqual(sphere.inertiaTensor(), initialSphere.inertiaTensor() * 2), "use density of the selected row");
    particleMaterials.host(1).setDensity(18);
    sphere.setRadiusAndParticleMaterialIndex(particleMaterials, 0.5, 1);
    require(isNearlyEqual(sphere.inverseMass() * 3, initialSphere.inverseMass()) &&
            isNearlyEqual(sphere.inverseInertiaTensor() * 3, initialSphere.inverseInertiaTensor()) && sphere.isValid(),
            "rebinding reads the current host density");
}
