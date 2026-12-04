/// @file bondFractureThresholdGpu.cu
#include "../CudaTestStream.h"

#include "execution/cpu/interactionForceAssembly.h"
#include "execution/gpu/interactionForceAssemblyKernel.h"
#include "execution/sharedCore/bondFunction.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace
{
    using namespace fundem;

    void requireCuda(cudaError_t status)
    {
        if (status != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }

    FUNDEM_MATH_HD bool isSectionBroken(Real tension, Real shear, Real cohesion, Real friction)
    {
        Real axialStress, bendingStress, shearStress;
        return isBondStrengthReached(axialStress, bendingStress, shearStress, {-tension, shear, 0}, {}, Vec3::unitX(),
                                   1, false, 2, cohesion, friction);
    }

    FUNDEM_MATH_HD int checkThresholds(Real belowTwo, Real aboveTwo, Real belowOne, Real aboveOne)
    {
        if (isSectionBroken(belowTwo, 0, 2, 0) || isSectionBroken(2, 0, 2, 0) || !isSectionBroken(aboveTwo, 0, 2, 0))
        {
            return 1;
        }
        if (isSectionBroken(0, belowTwo, 2, 0) || isSectionBroken(0, 2, 2, 0) || !isSectionBroken(0, aboveTwo, 2, 0))
        {
            return 2;
        }
        if (!isSectionBroken(1, 0, belowOne, 1) || !isSectionBroken(1, 0, 1, 1) || isSectionBroken(1, 0, aboveOne, 1))
        {
            return 3;
        }
        // (1 + 2^-52) * (1 - 2^-52) rounds to 1. A fused subtraction would give positive capacity.
        if (!isSectionBroken(1 - (aboveOne - 1), 0, 1, aboveOne))
        {
            return 4;
        }
        return 0;
    }

    __global__ void checkThresholdsKernel(int* failure, Real belowTwo, Real aboveTwo, Real belowOne, Real aboveOne)
    {
        *failure = checkThresholds(belowTwo, aboveTwo, belowOne, aboveOne);
    }

    void launchCheckStrictComparisons(cudaStream_t stream)
    {
        const Real belowTwo = std::nextafter(2.0, 0.0);
        const Real aboveTwo = std::nextafter(2.0, 3.0);
        const Real belowOne = std::nextafter(1.0, 0.0);
        const Real aboveOne = std::nextafter(1.0, 2.0);
        const int cpuFailure = checkThresholds(belowTwo, aboveTwo, belowOne, aboveOne);

        int gpuFailure = -1;
        int* deviceFailure = nullptr;
        requireCuda(cudaMallocAsync(&deviceFailure, sizeof(gpuFailure), stream));
        checkThresholdsKernel<<<1, 1, 0, stream>>>(deviceFailure, belowTwo, aboveTwo, belowOne, aboveOne);
        requireCuda(cudaGetLastError());
        requireCuda(cudaMemcpyAsync(&gpuFailure, deviceFailure, sizeof(gpuFailure), cudaMemcpyDeviceToHost, stream));
        requireCuda(cudaFreeAsync(deviceFailure, stream));
        requireCuda(cudaStreamSynchronize(stream));
        if (cpuFailure != 0 || gpuFailure != 0)
        {
            std::fprintf(stderr, "Brittle comparison case failed: CPU %d, GPU %d\n", cpuFailure, gpuFailure);
            throw std::runtime_error("Incorrect strict brittle comparison");
        }
    }

    void checkRotatedAssemblies(cudaStream_t stream)
    {
        constexpr int k_bondCount = 2000;
        ParticleMaterialStorage particleMaterials(1);
        particleMaterials.host(0).setDensity(1);
        particleMaterials.host(0).setYoungModulus(8);
        BondMaterialStorage bondMaterials(1);
        auto& bondMaterial = bondMaterials.host(0);
        bondMaterial.setYoungModulus(8);
        bondMaterial.setTensileStrength(2);
        bondMaterial.setCohesion(10);
        bondMaterial.setFractureEnabled(true);

        SphereStorage spheres(2 * k_bondCount);
        SphereRelatedInteractionStorage interactions;
        for (int row = 0; row < k_bondCount; ++row)
        {
            auto& master = spheres.host(2 * row);
            auto& slave = spheres.host(2 * row + 1);
            const Vec3 origin{0, 0, 4.0 * row};
            master.setRadiusAndParticleMaterialIndex(particleMaterials, 0.1, 0);
            slave.setRadiusAndParticleMaterialIndex(particleMaterials, 0.1, 0);
            master.setPosition(origin + Vec3::unitX());
            slave.setPosition(origin - Vec3::unitX());
            Bond bond;
            bond.setReferenceLength(2);
            bond.setParticlePair(spheres, origin, Vec3::unitX(), 2 * row, 2 * row + 1);
            bond.setStiffness(8, 0, 0, 0);
            bond.setBondMaterialIndexAndCrossSectionArea(bondMaterial, 0, 1);
            interactions.bonds().add(bond);

            const Quaternion orientation = Quaternion::fromUnitAxisAngle(Vec3::unitZ(), 0.001 * row);
            const Vec3 direction = rotateUnit(orientation, Vec3::unitX());
            master.setPosition(origin + 1.25 * direction);
            slave.setPosition(origin - direction);
            master.setOrientation(orientation);
            slave.setOrientation(orientation);
        }

        LinearContactMaterialStorage contactMaterials;
        spheres.upload(stream);
        particleMaterials.upload(stream);
        interactions.bonds().upload(stream);
        bondMaterials.upload(stream);
        launchAssembleInteractionForces(spheres, interactions, particleMaterials, contactMaterials, bondMaterials, 0);
        std::vector<Real> cpuDamage(k_bondCount);
        int cpuBroken = 0;
        for (int row = 0; row < k_bondCount; ++row)
        {
            cpuDamage[row] = interactions.bonds().host(row).damageFactor();
            if (cpuDamage[row] == 1)
            {
                ++cpuBroken;
            }
        }
        if (cpuBroken == 0 || cpuBroken == k_bondCount)
        {
            throw std::runtime_error("Rotated bonds did not exercise both sides of the brittle threshold");
        }

        launchAssembleInteractionForces(spheres, interactions, particleMaterials, contactMaterials, bondMaterials, 0, 0, stream);
        interactions.bonds().download(stream);
        for (int row = 0; row < k_bondCount; ++row)
        {
            const Real gpuDamage = interactions.bonds().host(row).damageFactor();
            if (cpuDamage[row] != gpuDamage)
            {
                std::fprintf(stderr, "Rotated bond %d: CPU damage %.17g, GPU damage %.17g\n", row, cpuDamage[row], gpuDamage);
                throw std::runtime_error("CPU and GPU brittle states differ");
            }
        }
    }
} // namespace

int main()
{
    fundem::test::CudaTestStream stream;
    launchCheckStrictComparisons(stream.get());
    checkRotatedAssemblies(stream.get());
}
