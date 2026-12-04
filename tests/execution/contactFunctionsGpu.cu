/// @file contactFunctionsGpu.cu
#include "../CudaTestStream.h"
#include "ContactFunctionCases.h"

#include "interaction/storage/LevelSetContactStorage.h"
#include "interaction/storage/SphereRelatedContactStorage.h"
#include "material/storage/LevelSetContactMaterialStorage.h"
#include "material/storage/LinearContactMaterialStorage.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

#include <cuda_runtime.h>

#include <stdexcept>

namespace
{
    using namespace fundem;

    __global__ void updateSphereRowKernel(
        SphereRelatedContactStorage::DeviceView contacts,
        SphereStorage::ConstDeviceView spheres,
        LevelSetParticleStorage::ConstDeviceView levelSets,
        LinearContactMaterialStorage::ConstDeviceView pairs,
        ParticleMaterialStorage::ConstDeviceView particleMaterials,
        Real timeStep)
    {
        auto contact = contacts.row(1);
        const auto master = spheres.row(1);
        const auto slave = levelSets.row(2);
        const auto pair = pairs.row(0);
        const auto masterParticleMaterial = particleMaterials.row(0);
        const auto slaveParticleMaterial = particleMaterials.row(1);
        using Record = SphereRelatedContact;
        using Pair = LinearContactMaterial;
        const Real overlap = contact.get<Contact::OverlapField>();
        const Real effectiveRadius = contact.get<Record::EffectiveRadiusField>();
        const bool usesHertzLaw = !pair.get<Pair::StiffnessEnabledField>();
        Real normalStiffness = pair.get<Pair::NormalStiffnessField>();
        Real slidingStiffness = pair.get<Pair::SlidingStiffnessField>();
        Real rollingStiffness = pair.get<Pair::RollingStiffnessField>();
        Real torsionalStiffness = pair.get<Pair::TorsionalStiffnessField>();
        if (usesHertzLaw)
        {
            computeHertzMindlinStiffness(normalStiffness, slidingStiffness, rollingStiffness, torsionalStiffness,
                masterParticleMaterial.get<ParticleMaterial::YoungModulusField>(), masterParticleMaterial.get<ParticleMaterial::PoissonRatioField>(),
                slaveParticleMaterial.get<ParticleMaterial::YoungModulusField>(), slaveParticleMaterial.get<ParticleMaterial::PoissonRatioField>(),
                effectiveRadius, overlap);
        }

        Real normalDamping = pair.get<Pair::NormalDampingCoefficientField>();
        Real slidingDamping = pair.get<Pair::SlidingDampingCoefficientField>();
        Real rollingDamping = pair.get<Pair::RollingDampingCoefficientField>();
        Real torsionalDamping = pair.get<Pair::TorsionalDampingCoefficientField>();
        if (!pair.get<Pair::DashpotDampingEnabledField>())
        {
            computeSphereContactDamping(normalDamping, slidingDamping, rollingDamping, torsionalDamping,
                usesHertzLaw, pair.get<Pair::DissipationCoefficientField>(), contact.get<Contact::EffectiveMassField>(),
                normalStiffness, slidingStiffness, rollingStiffness, torsionalStiffness);
        }

        const Vec3& normal = contact.get<Contact::NormalField>();
        const Vec3 relativeVelocity = computeRelativeContactVelocity(contact.get<Contact::PointField>(),
            master.get<PointMass::PositionField>(), master.get<PointMass::VelocityField>(),
            master.get<RigidBody::AngularVelocityField>(), slave.get<PointMass::PositionField>(),
            slave.get<PointMass::VelocityField>(), slave.get<RigidBody::AngularVelocityField>());
        Real& normalLoad = contact.get<Contact::NormalForceMagnitudeField>();
        Vec3& slidingSpring = contact.get<Record::SlidingSpringDeformationField>();
        contact.get<Contact::ForceField>() = updateContactForceAndSpring(
            slidingSpring, normalLoad,
            normal, relativeVelocity, overlap,
            normalStiffness, slidingStiffness,
            normalDamping, slidingDamping,
            pair.get<Pair::SlidingFrictionCoefficientField>(), timeStep);
        contact.get<Contact::NormalElasticEnergyField>() = computeNormalContactEnergy(overlap, normalStiffness, usesHertzLaw);
        contact.get<Record::SlidingElasticEnergyField>() = computeSpringElasticEnergy(slidingSpring, slidingStiffness);

        const Vec3 relativeAngularVelocity =
            master.get<RigidBody::AngularVelocityField>() - slave.get<RigidBody::AngularVelocityField>();
        Vec3& rollingSpring = contact.get<Record::RollingSpringDeformationField>();
        Vec3& torsionalSpring = contact.get<Record::TorsionalSpringDeformationField>();
        contact.get<Record::TorqueField>() = updateSphereContactTorqueAndSprings(
            rollingSpring, torsionalSpring,
            normal, relativeAngularVelocity, effectiveRadius, normalLoad,
            rollingStiffness, torsionalStiffness,
            rollingDamping, torsionalDamping,
            pair.get<Pair::RollingFrictionCoefficientField>(),
            pair.get<Pair::TorsionalFrictionCoefficientField>(), timeStep);
        contact.get<Record::RollingElasticEnergyField>() = computeSpringElasticEnergy(rollingSpring, rollingStiffness);
        contact.get<Record::TorsionalElasticEnergyField>() = computeSpringElasticEnergy(torsionalSpring, torsionalStiffness);
    }

    __global__ void updateNodeRowKernel(
        LevelSetContactStorage::DeviceView contacts,
        LevelSetParticleStorage::ConstDeviceView particles,
        LevelSetContactMaterialStorage::ConstDeviceView pairs,
        Real timeStep)
    {
        auto contact = contacts.row(1);
        const auto master = particles.row(1);
        const auto slave = particles.row(2);
        const auto pair = pairs.row(0);
        using Record = LevelSetContact;
        using Pair = LevelSetContactMaterial;
        Real normalStiffness = pair.get<Pair::NormalStiffnessPerUnitAreaField>();
        Real tangentialStiffness = pair.get<Pair::TangentialStiffnessPerUnitAreaField>();
        Real normalDamping = pair.get<Pair::NormalDampingCoefficientField>();
        Real tangentialDamping = pair.get<Pair::TangentialDampingCoefficientField>();
        computeLevelSetContactCoefficients(normalStiffness, tangentialStiffness, normalDamping, tangentialDamping,
            contact.get<Record::AreaField>(), contact.get<Contact::EffectiveMassField>(),
            master.get<PointMass::InverseMassField>(), slave.get<PointMass::InverseMassField>(),
            pair.get<Pair::DashpotDampingEnabledField>(), pair.get<Pair::DissipationCoefficientField>());

        const Vec3& normal = contact.get<Contact::NormalField>();
        const Vec3 relativeVelocity = computeRelativeContactVelocity(contact.get<Contact::PointField>(),
            master.get<PointMass::PositionField>(), master.get<PointMass::VelocityField>(),
            master.get<RigidBody::AngularVelocityField>(), slave.get<PointMass::PositionField>(),
            slave.get<PointMass::VelocityField>(), slave.get<RigidBody::AngularVelocityField>());
        Real& normalLoad = contact.get<Contact::NormalForceMagnitudeField>();
        const Real overlap = contact.get<Contact::OverlapField>();
        Vec3& tangentialSpring = contact.get<Record::TangentialSpringDeformationField>();
        contact.get<Contact::ForceField>() = updateContactForceAndSpring(
            tangentialSpring, normalLoad,
            normal, relativeVelocity, overlap,
            normalStiffness, tangentialStiffness,
            normalDamping, tangentialDamping,
            pair.get<Pair::TangentialFrictionCoefficientField>(), timeStep);
        contact.get<Contact::NormalElasticEnergyField>() = computeNormalContactEnergy(overlap, normalStiffness, false);
        contact.get<Record::TangentialElasticEnergyField>() = computeSpringElasticEnergy(tangentialSpring, tangentialStiffness);
    }

    void checkLaunch()
    {
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }
}

int main()
{
    using namespace fundem;
    test::CudaTestStream testStream;
    cudaStream_t stream = testStream.get();
    SphereRelatedContactStorage sphereContacts(2);
    SphereStorage spheres(2);
    LevelSetParticleStorage levelSets(3);
    LinearContactMaterialStorage linearPairs(1);
    ParticleMaterialStorage particleMaterials(2);
    sphereContacts.host(0).setForce({7, 8, 9});
    test::checkSphereContactResponse([&](
        SphereRelatedContact& contact,
        const Sphere& master,
        const LevelSetParticle& slave,
        const LinearContactMaterial& pair,
        const ParticleMaterial& masterParticleMaterial,
        const ParticleMaterial& slaveParticleMaterial,
        Real timeStep)
    {
        auto hostContact = contact;
        test::evaluateSphereContact(hostContact, master, slave, pair,
                                   masterParticleMaterial, slaveParticleMaterial, timeStep);
        sphereContacts.host(1) = contact;
        spheres.host(1) = master;
        levelSets.host(2) = slave;
        linearPairs.host(0) = pair;
        particleMaterials.host(0) = masterParticleMaterial;
        particleMaterials.host(1) = slaveParticleMaterial;
        sphereContacts.upload(stream);
        spheres.upload(stream);
        levelSets.upload(stream);
        linearPairs.upload(stream);
        particleMaterials.upload(stream);
        updateSphereRowKernel<<<1, 1, 0, stream>>>(sphereContacts.device(), spheres.readOnlyDevice(),
            levelSets.readOnlyDevice(), linearPairs.readOnlyDevice(), particleMaterials.readOnlyDevice(), timeStep);
        checkLaunch();
        sphereContacts.download(stream);
        test::checkValue(sphereContacts.host(0).force(), {7, 8, 9}, "other sphere contact row preserved");
        contact = sphereContacts.host(1);
        test::checkValue(contact.slidingSpringDeformation(), hostContact.slidingSpringDeformation(),
                         "same sliding direction on host and device");
        test::checkValue(contact.rollingSpringDeformation(), hostContact.rollingSpringDeformation(),
                         "same rolling direction on host and device");
    });

    LevelSetContactStorage nodeContacts(2);
    LevelSetContactMaterialStorage nodalPairs(1);
    nodeContacts.host(0).setForce({4, 5, 6});
    test::checkNodeContactResponse([&](
        LevelSetContact& contact,
        const LevelSetParticle& master,
        const LevelSetParticle& slave,
        const LevelSetContactMaterial& pair,
        Real timeStep)
    {
        nodeContacts.host(1) = contact;
        levelSets.host(1) = master;
        levelSets.host(2) = slave;
        nodalPairs.host(0) = pair;
        nodeContacts.upload(stream);
        levelSets.upload(stream);
        nodalPairs.upload(stream);
        updateNodeRowKernel<<<1, 1, 0, stream>>>(nodeContacts.device(), levelSets.readOnlyDevice(),
                                          nodalPairs.readOnlyDevice(), timeStep);
        checkLaunch();
        nodeContacts.download(stream);
        test::checkValue(nodeContacts.host(0).force(), {4, 5, 6}, "other node contact row preserved");
        contact = nodeContacts.host(1);
    });
}
