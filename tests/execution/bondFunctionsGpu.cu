/// @file bondFunctionsGpu.cu
#include "../CudaTestStream.h"
#include "BondFunctionCases.h"

#include "execution/gpu/interactionForceAssemblyKernel.h"

int main()
{
    using namespace fundem;
    test::CudaTestStream testStream;
    const auto stream = testStream.get();
    SphereStorage spheres(2);
    LevelSetParticleStorage levelSets(3);
    SphereRelatedInteractionStorage batch;
    ParticleMaterialStorage particleMaterials;
    LinearContactMaterialStorage contactMaterials;
    BondMaterialStorage bondMaterials(2);
    auto& bonds = batch.bonds();
    bonds.resizeHost(1);

    const auto evaluate = [&](
        Vec3& masterTorque,
        Vec3& slaveTorque,
        Bond& bond,
        const Sphere& master,
        const LevelSetParticle& slave,
        const BondMaterial& material)
    {
        spheres.host(1) = master;
        levelSets.host(2) = slave;
        bonds.host(0) = bond;
        bondMaterials.host(1) = material;
        spheres.upload(stream);
        levelSets.upload(stream);
        bonds.upload(stream);
        bondMaterials.upload(stream);
        launchAssembleInteractionForces(spheres, levelSets, batch, particleMaterials, contactMaterials, bondMaterials, 0, 0, stream);
        spheres.download<PointMass::ForceField, RigidBody::TorqueField>(stream);
        levelSets.download<PointMass::ForceField, RigidBody::TorqueField>(stream);
        bonds.download(stream);

        auto hostBond = bond;
        Vec3 hostMasterTorque, hostSlaveTorque;
        test::evaluateBondOnCpu(hostMasterTorque, hostSlaveTorque, hostBond, master, slave, material);
        bond = bonds.host(0);
        masterTorque = spheres.host(1).torque();
        slaveTorque = levelSets.host(2).torque();
        test::checkBondReactions(bond, spheres.host(1), levelSets.host(2));
        test::checkBondValue(bond.force(), hostBond.force(), "device force");
        test::checkBondValue(bond.sectionTorque(), hostBond.sectionTorque(), "device section torque");
        test::checkBondValue(masterTorque, hostMasterTorque, "device master torque");
        test::checkBondValue(slaveTorque, hostSlaveTorque, "device slave torque");
        test::checkBondEnergies(bond, hostBond.axialElasticEnergy(), hostBond.shearElasticEnergy(),
                                hostBond.bendingElasticEnergy(), hostBond.torsionalElasticEnergy());
        test::checkBondValue(bond.damageFactor(), hostBond.damageFactor(), "device damage");
        test::checkBondValue(bond.hasDamageStarted(), hostBond.hasDamageStarted(), "device damage initiation");
        test::checkBondValue(bond.maximumEffectiveDisplacement(), hostBond.maximumEffectiveDisplacement(),
                             "device maximum displacement");
    };
    test::checkBondElasticResponse(evaluate);
    test::checkBondStepEndOnset(evaluate);
    test::checkBondFractureResponse(evaluate);
}
