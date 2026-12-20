/// @file bondGpu.cu
#include "../CudaTestStream.h"
#include "interaction/storage/BondStorage.h"
#include "material/storage/BondMaterialStorage.h"
#include "math/Constants.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <stdexcept>

namespace
{
    using namespace fundem;

    __device__ bool hasExpectedEndpoints(const BondStorage::DeviceView& bonds, std::size_t bondIndex, bool isBeam)
    {
        // The mixed pair has a quarter-turn about z on the master and about x on the slave.
        const Vec3 masterPosition = isBeam ? Vec3{-1, -1, -2} : Vec3{-2, -2, -1};
        const Vec3 slavePosition = isBeam ? Vec3{-2, 3, -2} : Vec3{3, 0, 3};
        const Vec3 masterNormal = isBeam ? -Vec3::unitX() : -Vec3::unitZ();
        const Vec3 masterTangent1 = isBeam ? -Vec3::unitZ() : Vec3::unitY();
        const Vec3 masterTangent2 = isBeam ? -Vec3::unitY() : Vec3::unitX();
        const Vec3 slaveNormal = isBeam ? -Vec3::unitZ() : Vec3::unitZ();
        const Vec3 slaveTangent1 = isBeam ? -Vec3::unitY() : Vec3::unitY();
        return bonds.get<Bond::ReferenceMidpointField>(bondIndex) == (isBeam ? Vec3{5, 2, 4} : Vec3{1, 1, 1}) &&
            isNearlyEqual(bonds.get<Bond::ReferenceNormalField>(bondIndex), isBeam ? Vec3::unitY() : Vec3::unitZ()) &&
            isNearlyEqual(bonds.get<Bond::MasterEndpointLocalPositionField>(bondIndex), masterPosition) &&
            isNearlyEqual(bonds.get<Bond::SlaveEndpointLocalPositionField>(bondIndex), slavePosition) &&
            isNearlyEqual(bonds.get<Bond::MasterEndpointLocalNormalField>(bondIndex), masterNormal) &&
            isNearlyEqual(bonds.get<Bond::MasterEndpointLocalTangent1Field>(bondIndex), masterTangent1) &&
            isNearlyEqual(bonds.get<Bond::MasterEndpointLocalTangent2Field>(bondIndex), masterTangent2) &&
            isNearlyEqual(bonds.get<Bond::SlaveEndpointLocalNormalField>(bondIndex), slaveNormal) &&
            isNearlyEqual(bonds.get<Bond::SlaveEndpointLocalTangent1Field>(bondIndex), slaveTangent1) &&
            isNearlyEqual(bonds.get<Bond::SlaveEndpointLocalTangent2Field>(bondIndex), Vec3::unitX());
    }

    __global__ void checkBondFieldsKernel(
        BondStorage::DeviceView bonds,
        BondMaterialStorage::ConstDeviceView materials)
    {
        const std::size_t bondIndex = blockIdx.x * blockDim.x + threadIdx.x;
        if (bondIndex >= bonds.size_)
        {
            return;
        }

        const auto pairType = bonds.get<Bond::PairTypeField>(bondIndex);
        const bool isBeam = pairType == Bond::PairType::SphereLevelSet;
        const int materialIndex = bonds.get<Bond::BondMaterialIndexField>(bondIndex);
        const bool hasExpectedMaterial = materialIndex == (isBeam ? 0 : 1) &&
            static_cast<std::size_t>(materialIndex) < materials.size_ &&
            materials.get<BondMaterial::YoungModulusField>(materialIndex) == (isBeam ? 16 : 80);
        Bond bond;
        bond.*Bond::PairTypeField::k_member = pairType;
        const bool pairOnlyIsInvalid = !bond.isValid();
        bond.*Bond::BondMaterialIndexField::k_member = materialIndex;
        const bool completeBondIsValid = bond.isValid();
        bond.*Bond::PairTypeField::k_member = Bond::PairType::Unassigned;
        const bool materialOnlyIsInvalid = !bond.isValid();
        const bool fieldsMatch = pairOnlyIsInvalid && completeBondIsValid && materialOnlyIsInvalid &&
            hasExpectedMaterial && (isBeam || pairType == Bond::PairType::SphereSphere) &&
            bonds.get<Bond::MasterParticleIndexField>(bondIndex) == (isBeam ? 2 : 3) &&
            bonds.get<Bond::SlaveParticleIndexField>(bondIndex) == (isBeam ? 2 : 5) &&
            isNearlyEqual(bonds.get<Bond::ShearStiffnessField>(bondIndex), isBeam ? 6 * k_pi : 22) &&
            isNearlyEqual(bonds.get<Bond::CrossSectionAreaField>(bondIndex), isBeam ? k_pi : 0.25) &&
            bonds.get<Bond::ReferenceLengthField>(bondIndex) == (isBeam ? 2 : 4) &&
            hasExpectedEndpoints(bonds, bondIndex, isBeam) &&
            bonds.get<Bond::MaximumEffectiveDisplacementField>(bondIndex) == (isBeam ? 1 : 0.5) &&
            bonds.get<Bond::ForceField>(bondIndex) == Vec3::zero() &&
            !bonds.get<Bond::DamageStartedField>(bondIndex);
        bonds.get<Bond::DamageStartedField>(bondIndex) = fieldsMatch;
        bonds.get<Bond::DamageFactorField>(bondIndex) = fieldsMatch ? (isBeam ? 0.75 : 0.25) : -1;
        bonds.get<Bond::ForceField>(bondIndex) = isBeam ? Vec3::unitY() : Vec3::unitX();
    }

    void launchCheck(BondStorage& bonds, const BondMaterialStorage& materials, cudaStream_t stream)
    {
        checkBondFieldsKernel<<<1, 32, 0, stream>>>(bonds.device(), materials.readOnlyDevice());
        const cudaError_t launchStatus = cudaGetLastError();
        if (launchStatus != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(launchStatus));
        }
    }
}

int main()
{
    using namespace fundem;
    const test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    BondMaterialStorage materials(2);
    materials.host(0).setYoungModulus(16);
    materials.host(0).setPoissonRatio(0);
    materials.host(1).setYoungModulus(80);
    materials.upload(stream);

    SphereStorage spheres(6);
    LevelSetParticleStorage levelSets(3);
    spheres.host(3).setPosition({3, 3, 4});
    spheres.host(5).setPosition({-2, 1, -4});
    spheres.host(2).setPosition({4, 4, 6});
    spheres.host(2).setOrientation(Quaternion::fromUnitAxisAngle(Vec3::unitZ(), k_halfPi));
    levelSets.host(2).setPosition({7, -1, 1});
    levelSets.host(2).setOrientation(Quaternion::fromUnitAxisAngle(Vec3::unitX(), k_halfPi));

    Bond prescribedBond;
    prescribedBond.setParticlePair(spheres, {1, 1, 1}, {0, 0, 4}, 3, 5);
    prescribedBond.setBondMaterialIndexAndCrossSectionArea(materials.host(1), 1, 0.25);
    prescribedBond.setReferenceLength(4);
    prescribedBond.setStiffness(11, 22, 33, 44);
    Bond beamBond;
    beamBond.setBondMaterialIndexAndCrossSectionArea(materials.host(0), 0, 0);
    beamBond.setBeamStiffness(materials, 1, 2);
    beamBond.setParticlePair(spheres, levelSets, {5, 2, 4}, {0, 3, 0}, 2, 2);

    BondStorage bonds;
    bonds.add(prescribedBond);
    bonds.add(beamBond);
    bonds.host<Bond::MasterEndpointLocalTangent1Field>(0) = Vec3::zero();
    bonds.upload(stream);

    try
    {
        bonds.add(Bond{});
        std::fprintf(stderr, "Unassigned bond was accepted\n");
        return 1;
    }
    catch (const std::invalid_argument&)
    {
        if (bonds.size() != 2 || bonds.device().size_ != 2)
        {
            std::fprintf(stderr, "Rejected bond changed the uploaded row layout\n");
            return 1;
        }
    }

    // Leave only the repaired tangent on this host row. The kernel checks that its other five directions survive.
    bonds.host(0) = Bond{};
    bonds.host<Bond::MasterEndpointLocalTangent1Field>(0) = prescribedBond.masterEndpointLocalTangent1();
    bonds.upload<Bond::MasterEndpointLocalTangent1Field>(stream);
    bonds.host(0) = prescribedBond;

    bonds.host<Bond::MaximumEffectiveDisplacementField>(0) = 0.5;
    bonds.host<Bond::MaximumEffectiveDisplacementField>(1) = 1;
    bonds.host(0).setForce(Vec3::unitZ());
    bonds.upload<Bond::MaximumEffectiveDisplacementField>(stream);
    launchCheck(bonds, materials, stream);
    bonds.download<Bond::DamageStartedField, Bond::DamageFactorField>(stream);
    if (!bonds.host(0).hasDamageStarted() || !bonds.host(1).hasDamageStarted() ||
        bonds.host(0).damageFactor() != 0.25 || bonds.host(1).damageFactor() != 0.75 ||
        bonds.host(0).force() != Vec3::unitZ() || bonds.host(1).force() != Vec3::zero())
    {
        std::fprintf(stderr, "Bond storage selective transfer failed\n");
        return 1;
    }
    bonds.download<Bond::ForceField>(stream);
    if (bonds.host(0).force() != Vec3::unitX() || bonds.host(1).force() != Vec3::unitY())
    {
        std::fprintf(stderr, "Bond forces did not return to their owning rows\n");
        return 1;
    }

    bonds.removeAt(0);
    try
    {
        bonds.upload<Bond::ForceField>(stream);
        std::fprintf(stderr, "Partial bond upload succeeded immediately after row removal\n");
        return 1;
    }
    catch (const std::logic_error&)
    {
        // Removing the first row shifts the beam and requires a full upload.
    }
    bonds.host(0).setForce(Vec3::zero());
    bonds.host<Bond::DamageStartedField>(0) = false;
    bonds.upload(stream);
    launchCheck(bonds, materials, stream);
    bonds.download(stream);
    if (bonds.size() != 1 || bonds.host(0).bondMaterialIndex() != 0 || !bonds.host(0).hasDamageStarted() ||
        bonds.host(0).damageFactor() != 0.75 || bonds.host(0).force() != Vec3::unitY())
    {
        std::fprintf(stderr, "Shifted bond row lost its device fields\n");
        return 1;
    }
}
