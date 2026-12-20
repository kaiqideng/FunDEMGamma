/// @file bondMaterialGpu.cu
#include "../CudaTestStream.h"
#include "material/storage/BondMaterialStorage.h"
#include "material/types/BondMaterial.h"
#include "math/Constants.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>

namespace
{
    using namespace fundem;

    __global__ void checkBondMaterialFieldsKernel(BondMaterialStorage::DeviceView fields)
    {
        const std::size_t materialIndex = blockIdx.x * blockDim.x + threadIdx.x;
        if (materialIndex >= fields.size_)
        {
            return;
        }
        const Real scale = static_cast<Real>(materialIndex + 1);
        using FractureMode = BondMaterial::FractureMode;
        FractureMode& deviceMode = fields.get<BondMaterial::FractureModeField>(materialIndex);
        const FractureMode expectedMode = materialIndex == 0 ? FractureMode::FractureOnly : FractureMode::StiffnessSoftening;
        Real& internalFrictionCoefficient = fields.get<BondMaterial::InternalFrictionCoefficientField>(materialIndex);
        const Real expectedFrictionCoefficient = materialIndex == 0 ? 1.5 : 1.0;
        const bool match = deviceMode == expectedMode &&
            fields.get<BondMaterial::YoungModulusField>(materialIndex) == 3.0e9 * scale &&
            fields.get<BondMaterial::PoissonRatioField>(materialIndex) == 0.125 * scale &&
            fields.get<BondMaterial::CohesionField>(materialIndex) == 2.0e6 * scale &&
            fields.get<BondMaterial::TensileStrengthField>(materialIndex) == 5.0e6 * scale &&
            isNearlyEqual(internalFrictionCoefficient, expectedFrictionCoefficient) &&
            fields.get<BondMaterial::ModeICriticalEnergyField>(materialIndex) == 6 * scale &&
            fields.get<BondMaterial::ModeIICriticalEnergyField>(materialIndex) == 9 * scale &&
            fields.get<BondMaterial::ModeMixityExponentField>(materialIndex) == 1.5 * scale;
        fields.get<BondMaterial::ModeIICriticalEnergyField>(materialIndex) = match ? 12 * scale : -1;
        internalFrictionCoefficient = 0.25 * scale;
        deviceMode = materialIndex == 0 ? FractureMode::Disabled : FractureMode::FractureOnly;
    }
}

int main()
{
    using namespace fundem;
    const test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    BondMaterialStorage materials;
    constexpr std::size_t k_materialCount = 2;
    for (std::size_t materialIndex = 0; materialIndex < k_materialCount; ++materialIndex)
    {
        BondMaterial material;
        const Real scale = static_cast<Real>(materialIndex + 1);
        material.setYoungModulus(3.0e9 * scale);
        material.setPoissonRatio(0.125 * scale);
        material.setCohesion(2.0e6 * scale);
        material.setTensileStrength(5.0e6 * scale);
        material.setModeICriticalEnergy(3 * scale);
        material.setModeIICriticalEnergy(9 * scale);
        material.setModeMixityExponent(1.5 * scale);
        if (materials.add(material) != materialIndex)
        {
            std::fprintf(stderr, "Unexpected row index for bond material %zu\n", materialIndex);
            return 1;
        }
    }
    materials.upload(stream);
    for (std::size_t materialIndex = 0; materialIndex < materials.size(); ++materialIndex)
    {
        BondMaterial& material = materials.host(materialIndex);
        material.setModeICriticalEnergy(2 * material.modeICriticalEnergy());
        material.setModeIICriticalEnergy(0);
    }
    materials.upload<BondMaterial::ModeICriticalEnergyField>(stream);
    materials.host(0).setInternalFrictionCoefficient(1.5);
    materials.host(1).setInternalFrictionAngle(k_pi / 4);
    materials.upload<BondMaterial::InternalFrictionCoefficientField>(stream);
    materials.host(0).setFractureEnabled(true);
    materials.host(1).setFractureEnabled(true);
    materials.host(1).setStiffnessSofteningEnabled(true);
    materials.upload<BondMaterial::FractureModeField>(stream);
    checkBondMaterialFieldsKernel<<<1, 32, 0, stream>>>(materials.device());
    const cudaError_t launchStatus = cudaGetLastError();
    if (launchStatus != cudaSuccess)
    {
        std::fprintf(stderr, "checkBondMaterialFieldsKernel: %s\n", cudaGetErrorString(launchStatus));
        return 1;
    }
    for (std::size_t materialIndex = 0; materialIndex < materials.size(); ++materialIndex)
    {
        materials.host(materialIndex).setModeICriticalEnergy(0);
        materials.host(materialIndex).setInternalFrictionCoefficient(0);
    }
    materials.download<BondMaterial::ModeIICriticalEnergyField>(stream);
    for (std::size_t materialIndex = 0; materialIndex < materials.size(); ++materialIndex)
    {
        const BondMaterial& material = materials.host(materialIndex);
        const Real scale = static_cast<Real>(materialIndex + 1);
        if (material.internalFrictionCoefficient() != 0 || material.modeICriticalEnergy() != 0 ||
            material.modeIICriticalEnergy() != 12 * scale ||
            !material.isFractureEnabled() || material.isStiffnessSofteningEnabled() != (materialIndex == 1))
        {
            std::fprintf(stderr, "Bond material %zu field transfer failed\n", materialIndex);
            return 1;
        }
    }
    materials.host(0).setModeIICriticalEnergy(0);
    materials.download<BondMaterial::InternalFrictionCoefficientField>(stream);
    if (materials.host(0).internalFrictionCoefficient() != 0.25 || materials.host(1).internalFrictionCoefficient() != 0.5 ||
        materials.host(0).modeIICriticalEnergy() != 0 || !materials.host(1).isStiffnessSofteningEnabled())
    {
        std::fprintf(stderr, "Independent internal friction coefficient download failed\n");
        return 1;
    }
    materials.download<BondMaterial::FractureModeField>(stream);
    if (materials.host(0).isFractureEnabled() || materials.host(0).isStiffnessSofteningEnabled() ||
        !materials.host(1).isFractureEnabled() || materials.host(1).isStiffnessSofteningEnabled() ||
        materials.host(0).modeIICriticalEnergy() != 0)
    {
        std::fprintf(stderr, "Independent fracture-mode download failed\n");
        return 1;
    }
}
