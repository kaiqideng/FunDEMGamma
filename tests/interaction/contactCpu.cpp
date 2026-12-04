/// @file contactCpu.cpp
#include "data/DeviceLayout.h"
#include "interaction/types/Contact.h"
#include "interaction/types/GlobalSurfaceNode.h"
#include "interaction/types/LevelSetContact.h"
#include "interaction/types/SphereRelatedContact.h"
#include "math/Constants.h"
#include "math/Vec3.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace
{
    using namespace fundem;

    template <class... t_fields>
    constexpr std::size_t fieldCount(DeviceLayout<t_fields...>)
    {
        return sizeof...(t_fields);
    }

    using ExpectedContactLayout = DeviceLayout<Contact::MasterParticleIndexField, Contact::SlaveParticleIndexField,
                                               Contact::ForceField, Contact::PointField,
                                               Contact::NormalField, Contact::OverlapField, Contact::EffectiveMassField,
                                               Contact::NormalForceMagnitudeField, Contact::NormalElasticEnergyField>;
    static_assert(std::is_same_v<Contact::Layout, ExpectedContactLayout>);
    static_assert(fieldCount(SphereRelatedContact::Layout{}) == 17);
    using ExpectedLevelSetLayout = ExpectedContactLayout::Append<LevelSetContact::GlobalSurfaceNodeIndexField,
                                                                 LevelSetContact::AreaField,
                                                                 LevelSetContact::TangentialElasticEnergyField,
                                                                 LevelSetContact::TangentialSpringDeformationField>;
    static_assert(std::is_same_v<LevelSetContact::Layout, ExpectedLevelSetLayout>);

    template <class t_contact>
    constexpr auto hasTorque(int) -> decltype(&t_contact::torque, bool{})
    {
        return true;
    }

    template <class t_contact>
    constexpr bool hasTorque(...)
    {
        return false;
    }

    static_assert(!hasTorque<Contact>(0) && !hasTorque<LevelSetContact>(0));
    static_assert(hasTorque<SphereRelatedContact>(0));

    void require(bool success, const char* description)
    {
        if (!success)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }

    void checkCommonState(Contact& contact)
    {
        require(contact.masterParticleIndex() == -1 && contact.slaveParticleIndex() == -1, "unassigned endpoints");
        require(contact.point() == Vec3::zero() && contact.normal() == Vec3::zero() &&
                contact.overlap() == 0 && contact.effectiveMass() == 0, "zero initial geometry and mass");
        require(contact.force() == Vec3::zero() && contact.normalForceMagnitude() == 0 &&
                contact.normalElasticEnergy() == 0, "zero initial force and normal elastic energy");

        contact.setParticleIndices(3, 1);
        contact.setPoint({3, 2, 1});
        contact.setNormal(Vec3::unitY());
        contact.setOverlap(0.125);
        contact.setEffectiveMass(2);
        contact.setForce({1, 2, 3});

        require(contact.masterParticleIndex() == 3 && contact.slaveParticleIndex() == 1, "ordered endpoints");
        require(contact.point() == Vec3{3, 2, 1} && contact.normal() == Vec3::unitY() &&
                contact.overlap() == 0.125 && contact.effectiveMass() == 2,
                "contact geometry and effective mass");
        require(contact.force() == Vec3{1, 2, 3}, "contact force");

        contact.setNormal({0, 2, 0});
        require(contact.normal() == Vec3{0, 2, 0}, "non-unit normal stored unchanged");
    }

    void checkSphereArea()
    {
        SphereRelatedContact contact;
        contact.setEffectiveRadius(2);
        require(contact.area() == 0, "touching sphere");
        contact.setOverlap(-0.25);
        require(contact.area() == 0, "separated sphere");
        contact.setOverlap(0.25);
        require(contact.area() == k_pi * 0.5 && SphereRelatedContact::computeArea(2, 0.25) == k_pi * 0.5,
                "sphere area from current overlap");
        contact.setEffectiveRadius(4);
        require(contact.area() == k_pi, "sphere area from updated radius");
        contact.setEffectiveRadius(0);
        require(contact.area() == 0 && SphereRelatedContact::computeArea(-1, 0.25) == 0 &&
                SphereRelatedContact::computeArea(-1, -0.25) == 0, "nonpositive sphere radius");
    }

    void checkSphereRelatedContact()
    {
        SphereRelatedContact contact;
        checkCommonState(contact);
        require(contact.slidingElasticEnergy() == 0 && contact.slidingSpringDeformation() == Vec3::zero(),
                "zero initial sphere sliding state");
        contact.setSlidingSpringDeformation(Vec3::unitX());
        require(contact.slidingSpringDeformation() == Vec3::unitX(), "sphere sliding spring history");
        require(contact.torque() == Vec3::zero() && contact.effectiveRadius() == 0 &&
                contact.rollingElasticEnergy() == 0 && contact.torsionalElasticEnergy() == 0 &&
                contact.rollingSpringDeformation() == Vec3::zero() && contact.torsionalSpringDeformation() == Vec3::zero(),
                "zero initial rotational state");

        contact.setParticleIndices(1, 1);
        require(contact.masterParticleIndex() == 1 && contact.slaveParticleIndex() == 1,
                "equal row indices in sphere and level-set particle tables");
        contact.setTorque({4, 5, 6});
        contact.setEffectiveRadius(2.5);
        contact.setRollingSpringDeformation(Vec3::unitZ());
        contact.setTorsionalSpringDeformation(Vec3::unitY());
        require(contact.torque() == Vec3{4, 5, 6} && contact.effectiveRadius() == 2.5 &&
                contact.rollingSpringDeformation() == Vec3::unitZ() && contact.torsionalSpringDeformation() == Vec3::unitY(),
                "sphere rotational loads and history");

        contact.setEffectiveRadius(-2);
        contact.setRollingSpringDeformation({std::numeric_limits<Real>::quiet_NaN(), 0, 0});
        require(contact.effectiveRadius() == -2 && std::isnan(contact.rollingSpringDeformation().x),
                "unvalidated sphere properties");
    }

    void checkLevelSetContact()
    {
        LevelSetContact firstNodeContact;
        checkCommonState(firstNodeContact);
        require(firstNodeContact.area() == 0 && firstNodeContact.tangentialElasticEnergy() == 0 &&
                firstNodeContact.tangentialSpringDeformation() == Vec3::zero(), "zero initial nodal state");
        firstNodeContact.setArea(0.25);
        firstNodeContact.setTangentialSpringDeformation(Vec3::unitX());
        firstNodeContact.setOverlap(0.5);
        require(firstNodeContact.area() == 0.25, "stored nodal area");
        require(firstNodeContact.globalSurfaceNodeIndex() == -1, "unassigned global surface-node row");

        std::array<GlobalSurfaceNode, 3> globalSurfaceNodes;
        require(globalSurfaceNodes[0].geometrySurfaceNodeIndex() == -1 && globalSurfaceNodes[0].ownerParticleIndex() == -1,
                "unassigned geometry node and owning particle");
        globalSurfaceNodes[0].setIndices(21, 3);
        globalSurfaceNodes[1].setIndices(22, 3);
        globalSurfaceNodes[2].setIndices(21, 4);
        firstNodeContact.setGlobalSurfaceNodeIndex(0);
        LevelSetContact secondNodeContact = firstNodeContact;
        secondNodeContact.setGlobalSurfaceNodeIndex(1);
        secondNodeContact.setTangentialSpringDeformation(Vec3::unitZ());
        require(firstNodeContact.globalSurfaceNodeIndex() == 0 &&
                firstNodeContact.tangentialSpringDeformation() == Vec3::unitX() &&
                secondNodeContact.masterParticleIndex() == 3 && secondNodeContact.slaveParticleIndex() == 1 &&
                secondNodeContact.globalSurfaceNodeIndex() == 1 &&
                secondNodeContact.tangentialSpringDeformation() == Vec3::unitZ(), "separate node histories on the same pair");

        LevelSetContact otherOwnerContact;
        otherOwnerContact.setParticleIndices(4, 1);
        otherOwnerContact.setGlobalSurfaceNodeIndex(2);
        const auto& firstOwnerNode = globalSurfaceNodes.at(firstNodeContact.globalSurfaceNodeIndex());
        const auto& otherOwnerNode = globalSurfaceNodes.at(otherOwnerContact.globalSurfaceNodeIndex());
        require(firstOwnerNode.geometrySurfaceNodeIndex() == 21 && otherOwnerNode.geometrySurfaceNodeIndex() == 21 &&
                firstOwnerNode.ownerParticleIndex() == firstNodeContact.masterParticleIndex() &&
                otherOwnerNode.ownerParticleIndex() == otherOwnerContact.masterParticleIndex(),
                "distinct global rows for two owners of the same geometry node");

        firstNodeContact.setParticleIndices(3, 0);
        require(firstNodeContact.globalSurfaceNodeIndex() == 0, "setting endpoints preserves the global node row");
        firstNodeContact.setGlobalSurfaceNodeIndex(-2);
        require(firstNodeContact.globalSurfaceNodeIndex() == -2, "unvalidated global surface-node index");
    }
}

int main()
{
    checkSphereArea();
    checkSphereRelatedContact();
    checkLevelSetContact();
}
