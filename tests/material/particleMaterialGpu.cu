/// @file particleMaterialGpu.cu
#include "../CudaTestStream.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "material/types/ParticleMaterial.h"
#include "math/Constants.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>

namespace
{
    using namespace fundem;

    __global__ void checkParticleMaterialFieldsKernel(ParticleMaterialStorage::DeviceView fields)
    {
        const std::size_t particleMaterialIndex = blockIdx.x * blockDim.x + threadIdx.x;
        if (particleMaterialIndex >= fields.size_)
        {
            return;
        }
        const bool fieldsMatch =
            fields.get<ParticleMaterial::DensityField>(particleMaterialIndex) == (particleMaterialIndex == 0 ? 2600.0 : 7800.0) &&
            fields.get<ParticleMaterial::YoungModulusField>(particleMaterialIndex) == (particleMaterialIndex == 0 ? 7.0e10 : 2.0e11) &&
            fields.get<ParticleMaterial::PoissonRatioField>(particleMaterialIndex) == (particleMaterialIndex == 0 ? -0.125 : 0.25);
        const Real updatedPoissonRatio = particleMaterialIndex == 0 ? 0.125 : 0.375;
        fields.get<ParticleMaterial::PoissonRatioField>(particleMaterialIndex) = fieldsMatch ? updatedPoissonRatio : -1.0;
    }
}

int main()
{
    using namespace fundem;
    const test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    ParticleMaterialStorage particleMaterials(2);
    for (std::size_t particleMaterialIndex = 0; particleMaterialIndex < particleMaterials.size(); ++particleMaterialIndex)
    {
        ParticleMaterial& particleMaterial = particleMaterials.host(particleMaterialIndex);
        particleMaterial.setDensity(particleMaterialIndex == 0 ? 2500.0 : 7700.0);
        particleMaterial.setYoungModulus(particleMaterialIndex == 0 ? 7.0e10 : 2.0e11);
        particleMaterial.setPoissonRatio(particleMaterialIndex == 0 ? -0.125 : 0.25);
    }
    particleMaterials.upload(stream);

    // Change two host properties and upload only density. The GPU must retain the original modulus.
    for (std::size_t particleMaterialIndex = 0; particleMaterialIndex < particleMaterials.size(); ++particleMaterialIndex)
    {
        ParticleMaterial& particleMaterial = particleMaterials.host(particleMaterialIndex);
        particleMaterial.setDensity(particleMaterial.density() + 100.0);
        particleMaterial.setYoungModulus(1.0e10);
    }
    particleMaterials.upload<ParticleMaterial::DensityField>(stream);
    checkParticleMaterialFieldsKernel<<<1, 32, 0, stream>>>(particleMaterials.device());
    const cudaError_t launchStatus = cudaGetLastError();
    if (launchStatus != cudaSuccess)
    {
        std::fprintf(stderr, "checkParticleMaterialFieldsKernel: %s\n", cudaGetErrorString(launchStatus));
        return 1;
    }

    particleMaterials.download<ParticleMaterial::PoissonRatioField>(stream);
    for (std::size_t particleMaterialIndex = 0; particleMaterialIndex < particleMaterials.size(); ++particleMaterialIndex)
    {
        ParticleMaterial& particleMaterial = particleMaterials.host(particleMaterialIndex);
        const Real expectedPoissonRatio = particleMaterialIndex == 0 ? 0.125 : 0.375;
        if (particleMaterial.poissonRatio() != expectedPoissonRatio || particleMaterial.youngModulus() != 1.0e10)
        {
            std::fprintf(stderr, "Particle material %zu field round trip failed\n", particleMaterialIndex);
            return 1;
        }
        particleMaterial = ParticleMaterial{};
    }

    particleMaterials.download(stream);
    for (std::size_t particleMaterialIndex = 0; particleMaterialIndex < particleMaterials.size(); ++particleMaterialIndex)
    {
        const ParticleMaterial& particleMaterial = particleMaterials.host(particleMaterialIndex);
        if (particleMaterial.density() != (particleMaterialIndex == 0 ? 2600.0 : 7800.0) ||
            particleMaterial.youngModulus() != (particleMaterialIndex == 0 ? 7.0e10 : 2.0e11) ||
            particleMaterial.poissonRatio() != (particleMaterialIndex == 0 ? 0.125 : 0.375))
        {
            std::fprintf(stderr, "Particle material %zu full download failed\n", particleMaterialIndex);
            return 1;
        }
    }
}
