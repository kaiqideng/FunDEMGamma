/// @file contactMaterialGpu.cu
#include "../CudaTestStream.h"
#include "material/storage/LevelSetContactMaterialStorage.h"
#include "material/storage/LinearContactMaterialStorage.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "math/Constants.h"
#include "math/Indexing.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace
{
    using namespace fundem;

    __global__ void checkContactMaterialFieldsKernel(
        LinearContactMaterialStorage::DeviceView linear,
        LevelSetContactMaterialStorage::DeviceView levelSet)
    {
        using Linear = LinearContactMaterial;
        using LevelSet = LevelSetContactMaterial;
        const bool linearFieldsMatch = linear.get<Linear::FirstParticleMaterialIndexField>(0) == 2 &&
            linear.get<Linear::SecondParticleMaterialIndexField>(0) == 5 &&
            linear.get<Linear::NormalStiffnessField>(0) == 1 && linear.get<Linear::SlidingStiffnessField>(0) == 2 &&
            linear.get<Linear::RollingStiffnessField>(0) == 3 && linear.get<Linear::TorsionalStiffnessField>(0) == 4 &&
            linear.get<Linear::NormalDampingCoefficientField>(0) == 5 &&
            linear.get<Linear::SlidingDampingCoefficientField>(0) == 6 &&
            linear.get<Linear::RollingDampingCoefficientField>(0) == 7 &&
            linear.get<Linear::TorsionalDampingCoefficientField>(0) == 8 &&
            linear.get<Linear::SlidingFrictionCoefficientField>(0) == 0.125 &&
            linear.get<Linear::RollingFrictionCoefficientField>(0) == 0.25 &&
            linear.get<Linear::TorsionalFrictionCoefficientField>(0) == 0.5 &&
            linear.get<Linear::DissipationCoefficientField>(0) == 1.5 &&
            linear.get<Linear::StiffnessEnabledField>(0) && !linear.get<Linear::DashpotDampingEnabledField>(0);
        linear.get<Linear::NormalDampingCoefficientField>(0) = linearFieldsMatch ? 50 : -1;
        linear.get<Linear::DashpotDampingEnabledField>(0) = true;
        linear.get<Linear::DissipationCoefficientField>(0) = 0.75;

        const bool levelSetFieldsMatch = levelSet.get<LevelSet::FirstParticleMaterialIndexField>(0) == 3 &&
            levelSet.get<LevelSet::SecondParticleMaterialIndexField>(0) == 3 &&
            levelSet.get<LevelSet::NormalStiffnessPerUnitAreaField>(0) == 10 &&
            levelSet.get<LevelSet::TangentialStiffnessPerUnitAreaField>(0) == 20 &&
            levelSet.get<LevelSet::NormalDampingCoefficientField>(0) == 30 &&
            levelSet.get<LevelSet::TangentialDampingCoefficientField>(0) == 40 &&
            levelSet.get<LevelSet::TangentialFrictionCoefficientField>(0) == 0.75 &&
            isNearlyEqual(levelSet.get<LevelSet::DissipationCoefficientField>(0), 0.7071067811865475) &&
            levelSet.get<LevelSet::DashpotDampingEnabledField>(0);
        levelSet.get<LevelSet::TangentialDampingCoefficientField>(0) = levelSetFieldsMatch ? 80 : -1;
        levelSet.get<LevelSet::DashpotDampingEnabledField>(0) = false;
        levelSet.get<LevelSet::DissipationCoefficientField>(0) = 0.25;
    }

    __global__ void checkIndexedPairsKernel(
        LinearContactMaterialStorage::DeviceView linear,
        LevelSetContactMaterialStorage::DeviceView levelSet,
        Real expectedUpdatedStiffness)
    {
        using Linear = LinearContactMaterial;
        using LevelSet = LevelSetContactMaterial;
        const int firstParticleMaterialIndex = static_cast<int>(threadIdx.x);
        const int secondParticleMaterialIndex = static_cast<int>(threadIdx.y);
        if (firstParticleMaterialIndex > secondParticleMaterialIndex)
        {
            return;
        }
        const auto pairRow = unorderedPairIndex(secondParticleMaterialIndex, firstParticleMaterialIndex);
        // Only the (0,0) and (1,1) pairs were set; all other rows were filled with defaults.
        const bool isUpdatedPair = firstParticleMaterialIndex == 1 && secondParticleMaterialIndex == 1;
        const Real expectedStiffness = isUpdatedPair ? expectedUpdatedStiffness : (secondParticleMaterialIndex == 0 ? 2 : 0);
        const bool linearMatches = linear.get<Linear::FirstParticleMaterialIndexField>(pairRow) == firstParticleMaterialIndex &&
            linear.get<Linear::SecondParticleMaterialIndexField>(pairRow) == secondParticleMaterialIndex &&
            linear.get<Linear::NormalStiffnessField>(pairRow) == expectedStiffness &&
            linear.get<Linear::SlidingStiffnessField>(pairRow) == 0;
        const bool levelSetMatches = levelSet.get<LevelSet::FirstParticleMaterialIndexField>(pairRow) == firstParticleMaterialIndex &&
            levelSet.get<LevelSet::SecondParticleMaterialIndexField>(pairRow) == secondParticleMaterialIndex &&
            levelSet.get<LevelSet::NormalStiffnessPerUnitAreaField>(pairRow) == 10 * expectedStiffness &&
            levelSet.get<LevelSet::TangentialStiffnessPerUnitAreaField>(pairRow) == 0;
        linear.get<Linear::NormalDampingCoefficientField>(pairRow) = linearMatches ? 1 : -1;
        levelSet.get<LevelSet::NormalDampingCoefficientField>(pairRow) = levelSetMatches ? 1 : -1;
    }

    template <class t_field, class t_storage>
    void checkFullUploadRequired(t_storage& storage, cudaStream_t stream)
    {
        try
        {
            storage.template upload<t_field>(stream);
        }
        catch (const std::logic_error&)
        {
            return;
        }
        throw std::runtime_error("A growing contact material table accepted a partial upload");
    }

    void launchCheckIndexedPairs(cudaStream_t stream)
    {
        ParticleMaterialStorage particleMaterials(2);
        LinearContactMaterialStorage linearMaterials;
        LevelSetContactMaterialStorage levelSetMaterials;
        LinearContactMaterial linear;
        LevelSetContactMaterial levelSet;
        linear.setParticleMaterialIndices(particleMaterials, 0, 0);
        levelSet.setParticleMaterialIndices(particleMaterials, 0, 0);
        linear.setNormalStiffness(2);
        levelSet.setNormalStiffnessPerUnitArea(20);
        levelSet.setTangentialStiffnessPerUnitArea(0);
        linearMaterials.add(linear);
        levelSetMaterials.add(levelSet);
        linearMaterials.upload(stream);
        levelSetMaterials.upload(stream);

        linear.setParticleMaterialIndices(particleMaterials, 1, 1);
        levelSet.setParticleMaterialIndices(particleMaterials, 1, 1);
        const auto checkRejectedGrowth = [](auto& table, auto invalidPair)
        {
            invalidPair.setNormalDampingCoefficient(-1);
            try
            {
                table.add(invalidPair);
            }
            catch (const std::invalid_argument&)
            {
                if (table.size() != 1)
                {
                    throw std::runtime_error("An invalid pair grew the uploaded table");
                }
                table.device();
                return;
            }
            throw std::runtime_error("An uploaded table accepted an invalid contact material");
        };
        checkRejectedGrowth(linearMaterials, linear);
        checkRejectedGrowth(levelSetMaterials, levelSet);
        linear.setNormalStiffness(5);
        levelSet.setNormalStiffnessPerUnitArea(50);
        linearMaterials.add(linear);
        levelSetMaterials.add(levelSet);
        checkFullUploadRequired<LinearContactMaterial::NormalStiffnessField>(linearMaterials, stream);
        checkFullUploadRequired<LevelSetContactMaterial::NormalStiffnessPerUnitAreaField>(levelSetMaterials, stream);
        linearMaterials.upload(stream);
        levelSetMaterials.upload(stream);

        linearMaterials.ensureParticleMaterialCount(3);
        levelSetMaterials.ensureParticleMaterialCount(3);
        if (linearMaterials.size() != 6 || levelSetMaterials.size() != 6)
        {
            throw std::runtime_error("Three particle materials require six contact material pairs");
        }
        checkFullUploadRequired<LinearContactMaterial::NormalStiffnessField>(linearMaterials, stream);
        checkFullUploadRequired<LevelSetContactMaterial::NormalStiffnessPerUnitAreaField>(levelSetMaterials, stream);
        linearMaterials.upload(stream);
        levelSetMaterials.upload(stream);

        const auto launchCheckDevicePairs = [&](Real expectedUpdatedStiffness)
        {
            checkIndexedPairsKernel<<<1, dim3(3, 3), 0, stream>>>(linearMaterials.device(), levelSetMaterials.device(),
                                                                  expectedUpdatedStiffness);
            const cudaError_t launchStatus = cudaGetLastError();
            if (launchStatus != cudaSuccess)
            {
                throw std::runtime_error(cudaGetErrorString(launchStatus));
            }
            linearMaterials.download<LinearContactMaterial::NormalDampingCoefficientField>(stream);
            levelSetMaterials.download<LevelSetContactMaterial::NormalDampingCoefficientField>(stream);
            for (int row = 0; row < 6; ++row)
            {
                if (linearMaterials.host(row).normalDampingCoefficient() != 1 ||
                    levelSetMaterials.host(row).normalDampingCoefficient() != 1)
                {
                    throw std::runtime_error("Device lookup selected the wrong indexed contact material");
                }
            }
        };
        linear.setNormalStiffness(7);
        linear.setSlidingStiffness(3);
        levelSet.setNormalStiffnessPerUnitArea(70);
        levelSet.setTangentialStiffnessPerUnitArea(30);
        linearMaterials.add(linear);
        levelSetMaterials.add(levelSet);
        // An already covered material count must keep the uploaded layout and its existing device values.
        linearMaterials.ensureParticleMaterialCount(2);
        levelSetMaterials.ensureParticleMaterialCount(2);
        if (linearMaterials.size() != 6 || levelSetMaterials.size() != 6)
        {
            throw std::runtime_error("Ensuring a smaller particle material count removed contact material rows");
        }
        launchCheckDevicePairs(5);

        // The other stiffness columns retain their previous device values.
        linearMaterials.upload<LinearContactMaterial::NormalStiffnessField>(stream);
        levelSetMaterials.upload<LevelSetContactMaterial::NormalStiffnessPerUnitAreaField>(stream);
        launchCheckDevicePairs(7);
    }

}

int main()
{
    using namespace fundem;
    const test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    launchCheckIndexedPairs(stream);
    ParticleMaterialStorage particleMaterials(6);
    LinearContactMaterialStorage linearMaterials(1);
    LinearContactMaterial& linear = linearMaterials.host(0);
    linear.setParticleMaterialIndices(particleMaterials, 5, 2);
    linear.setNormalStiffness(1);
    linear.setSlidingStiffness(2);
    linear.setRollingStiffness(3);
    linear.setTorsionalStiffness(4);
    linear.setNormalDampingCoefficient(5);
    linear.setSlidingDampingCoefficient(6);
    linear.setRollingDampingCoefficient(7);
    linear.setTorsionalDampingCoefficient(8);
    linear.setSlidingFrictionCoefficient(0.125);
    linear.setRollingFrictionCoefficient(0.25);
    linear.setTorsionalFrictionCoefficient(0.5);
    linearMaterials.upload(stream);
    linear.setStiffnessEnabled(true);
    linear.setDashpotDampingEnabled(true);
    linear.setDissipationCoefficient(1.5);
    linearMaterials.upload<LinearContactMaterial::StiffnessEnabledField,
                           LinearContactMaterial::DissipationCoefficientField>(stream);

    LevelSetContactMaterialStorage levelSetMaterials(1);
    LevelSetContactMaterial& levelSet = levelSetMaterials.host(0);
    levelSet.setParticleMaterialIndices(particleMaterials, 3, 3);
    levelSet.setNormalStiffnessPerUnitArea(10);
    levelSet.setTangentialStiffnessPerUnitArea(15);
    levelSet.setNormalDampingCoefficient(30);
    levelSet.setTangentialDampingCoefficient(40);
    levelSet.setTangentialFrictionCoefficient(0.75);
    levelSet.setDashpotDampingEnabled(true);
    levelSetMaterials.upload(stream);
    levelSet.setTangentialStiffnessPerUnitArea(20);
    levelSet.setDashpotDampingEnabled(false);
    levelSet.setRestitutionCoefficient(std::exp(-k_pi));
    levelSetMaterials.upload<LevelSetContactMaterial::TangentialStiffnessPerUnitAreaField,
                             LevelSetContactMaterial::DissipationCoefficientField>(stream);

    checkContactMaterialFieldsKernel<<<1, 1, 0, stream>>>(linearMaterials.device(), levelSetMaterials.device());
    const cudaError_t launchStatus = cudaGetLastError();
    if (launchStatus != cudaSuccess)
    {
        std::fprintf(stderr, "checkContactMaterialFieldsKernel: %s\n", cudaGetErrorString(launchStatus));
        return 1;
    }
    linear.setDashpotDampingEnabled(false);
    levelSet.setDashpotDampingEnabled(true);
    linearMaterials.download<LinearContactMaterial::NormalDampingCoefficientField>(stream);
    levelSetMaterials.download<LevelSetContactMaterial::TangentialDampingCoefficientField>(stream);
    if (linear.normalDampingCoefficient() != 50 || linear.isDashpotDampingEnabled() ||
        levelSet.tangentialDampingCoefficient() != 80 || !levelSet.isDashpotDampingEnabled())
    {
        std::fprintf(stderr, "Contact material coefficient transfer failed\n");
        return 1;
    }

    linear.setNormalDampingCoefficient(0);
    levelSet.setTangentialDampingCoefficient(0);
    linear.setDissipationCoefficient(0);
    levelSet.setDissipationCoefficient(0);
    linearMaterials.download<LinearContactMaterial::DashpotDampingEnabledField>(stream);
    levelSetMaterials.download<LevelSetContactMaterial::DashpotDampingEnabledField>(stream);
    if (!linear.isDashpotDampingEnabled() || levelSet.isDashpotDampingEnabled() ||
        linear.normalDampingCoefficient() != 0 || levelSet.tangentialDampingCoefficient() != 0 ||
        linear.dissipationCoefficient() != 0 || levelSet.dissipationCoefficient() != 0)
    {
        std::fprintf(stderr, "Contact material switch transfer failed\n");
        return 1;
    }

    linearMaterials.download<LinearContactMaterial::DissipationCoefficientField>(stream);
    levelSetMaterials.download<LevelSetContactMaterial::DissipationCoefficientField>(stream);
    if (linear.dissipationCoefficient() != 0.75 || levelSet.dissipationCoefficient() != 0.25)
    {
        std::fprintf(stderr, "Contact dissipation field transfer failed\n");
        return 1;
    }
}
