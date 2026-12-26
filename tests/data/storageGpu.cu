/// @file storageGpu.cu
#include "../CudaTestStream.h"
#include "data/HostDeviceStorage.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "material/types/ParticleMaterial.h"
#include "math/Constants.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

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

    template <class t_operation>
    void expectBlocked(const t_operation& operation, const char* description)
    {
        try
        {
            operation();
        }
        catch (const std::logic_error&)
        {
            return;
        }
        require(false, description);
    }

    void checkNeedsFullUpload(ParticleMaterialStorage& particleMaterials, cudaStream_t stream)
    {
        expectBlocked([&]
            {
                particleMaterials.upload<ParticleMaterial::DensityField>(stream);
            }, "block partial upload");
        expectBlocked([&]
        {
            particleMaterials.upload<ParticleMaterial::DensityField, ParticleMaterial::YoungModulusField, ParticleMaterial::PoissonRatioField>(stream);
        }, "block explicit field uploads until full upload");
        expectBlocked([&]
            {
                particleMaterials.download(stream);
            }, "block full download");
        expectBlocked([&]
            {
                particleMaterials.download<ParticleMaterial::DensityField>(stream);
            }, "block partial download");
        expectBlocked([&]
            {
                particleMaterials.device();
            }, "block full view");
        expectBlocked([&]
            {
                particleMaterials.device<ParticleMaterial::DensityField>();
            }, "block partial view");
    }

    ParticleMaterial makeParticleMaterial(Real density)
    {
        ParticleMaterial particleMaterial;
        particleMaterial.setDensity(density);
        particleMaterial.setYoungModulus(10 * density);
        return particleMaterial;
    }

    __global__ void markRowsKernel(ParticleMaterialStorage::DeviceView fields)
    {
        const std::size_t row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row < fields.size_)
        {
            const Real density = fields.get<ParticleMaterial::DensityField>(row);
            const Real modulus = fields.get<ParticleMaterial::YoungModulusField>(row);
            fields.get<ParticleMaterial::YoungModulusField>(row) = modulus == 10 * density ? density + row : -1;
        }
    }

    void launchCheckRowGrowthDevice(cudaStream_t stream)
    {
        ParticleMaterialStorage particleMaterials(1);
        particleMaterials.host(0) = makeParticleMaterial(2);
        particleMaterials.upload(stream);
        markRowsKernel<<<1, 1, 0, stream>>>(particleMaterials.device());
        require(cudaGetLastError() == cudaSuccess, "mark original device row");
        particleMaterials.host(0).setYoungModulus(83);
        particleMaterials.host(0).setDensity(7);

        particleMaterials.ensureRowsDevice(3, stream);
        require(particleMaterials.size() == 1 && particleMaterials.device().size_ == 3 &&
                    particleMaterials.host(0).youngModulus() == 83,
                "device growth preserves the independent host prefix");
        const Real tailDensity = 13;
        Real* deviceDensities = particleMaterials.device<ParticleMaterial::DensityField>().data_;
        const auto writeStatus = cudaMemcpyAsync(deviceDensities + 2, &tailDensity, sizeof(tailDensity),
                                                 cudaMemcpyHostToDevice, stream);
        require(writeStatus == cudaSuccess, "write a device-only material");
        particleMaterials.upload<ParticleMaterial::DensityField>(stream);
        require(particleMaterials.size() == 1 && particleMaterials.device().size_ == 3,
                "upload only the existing host prefix");
        particleMaterials.host(0).setDensity(8);
        particleMaterials.downloadPrefix<ParticleMaterial::YoungModulusField, ParticleMaterial::PoissonRatioField>(
            2, stream);
        require(particleMaterials.size() == 2 && particleMaterials.device().size_ == 3 &&
                    particleMaterials.host(0).density() == 8 && particleMaterials.host(0).youngModulus() == 2 &&
                    particleMaterials.host(1).density() == 0,
                "selected prefix download preserves unselected host values and the device tail");
        particleMaterials.download<ParticleMaterial::YoungModulusField>(stream);
        require(particleMaterials.size() == 3 && particleMaterials.host(0).youngModulus() == 2 &&
                particleMaterials.host(2).youngModulus() == 0 && particleMaterials.host(2).density() == 0,
                "partial download retains the GPU prefix and defaults unselected fields on new host rows");

        particleMaterials.ensureRowsDevice(4, stream);
        particleMaterials.download(stream);
        require(particleMaterials.size() == 4 && particleMaterials.host(0).density() == 7 && particleMaterials.host(2).density() == 13,
                "full download appends rows and preserves device values beyond the partial upload");
        particleMaterials.ensureRowsDevice(5, stream);
        particleMaterials.upload(stream);
        require(particleMaterials.device().size_ == 4, "full upload restores the host row count");
        particleMaterials.ensureRowsDevice(5, stream);
        particleMaterials.removeAt(1);
        checkNeedsFullUpload(particleMaterials, stream);
    }

    void checkRowShrinkDevice(cudaStream_t stream)
    {
        ParticleMaterialStorage particleMaterials(2);
        particleMaterials.host(1) = makeParticleMaterial(13);
        particleMaterials.upload(stream);
        const Real* allocation = particleMaterials.device<ParticleMaterial::DensityField>().data_;
        particleMaterials.resizeRowsDevice(1, stream);
        particleMaterials.host(0).setDensity(5);
        particleMaterials.upload<ParticleMaterial::DensityField>(stream);
        require(particleMaterials.device().size_ == 1 && particleMaterials.size() == 2 &&
                    particleMaterials.host(1).density() == 13,
                "shrink device rows independently and upload the common prefix");

        particleMaterials.resizeRowsDevice(2, stream);
        require(particleMaterials.device<ParticleMaterial::DensityField>().data_ == allocation,
                "reuse allocation after shrink");
        particleMaterials.download(stream);
        require(particleMaterials.host(0).density() == 5 && particleMaterials.host(1).density() == 0 &&
                particleMaterials.host(1).youngModulus() == 0, "default newly exposed device rows");

        particleMaterials.resizeRowsDevice(0, stream);
        particleMaterials.upload<ParticleMaterial::DensityField>(stream);
        require(particleMaterials.size() == 2 && particleMaterials.device().size_ == 0,
                "field upload respects empty device layout");
        particleMaterials.download<ParticleMaterial::DensityField>(stream);
        require(particleMaterials.size() == 0, "empty device snapshot clears host rows on download");
    }

    void launchCheckResizeRows(cudaStream_t stream)
    {
        ParticleMaterialStorage particleMaterials(1);
        particleMaterials.host(0) = makeParticleMaterial(2);
        particleMaterials.resizeRows(2, stream);
        markRowsKernel<<<1, 2, 0, stream>>>(particleMaterials.device());
        require(cudaGetLastError() == cudaSuccess, "mark prepared device rows");
        particleMaterials.host(0).setYoungModulus(83);
        particleMaterials.resizeRows(3, stream);
        require(particleMaterials.size() == 3 && particleMaterials.device().size_ == 3 &&
                particleMaterials.host(0).youngModulus() == 83 && particleMaterials.host(2).youngModulus() == 0,
                "grow both tables while retaining the host prefix");
        particleMaterials.resizeRows(3, stream);
        particleMaterials.download<ParticleMaterial::YoungModulusField>(stream);
        require(particleMaterials.host(0).youngModulus() == 2 && particleMaterials.host(1).youngModulus() == 1 &&
                particleMaterials.host(2).youngModulus() == 0, "preserve the independent device prefix and default its tail");
        particleMaterials.add(makeParticleMaterial(15));
        particleMaterials.host(0).setDensity(9);
        particleMaterials.resizeRows(1, stream);
        particleMaterials.download(stream);
        require(particleMaterials.size() == 1 && particleMaterials.host(0).density() == 9, "upload the retained pending host layout");
        particleMaterials.resizeRows(0, stream);
        require(particleMaterials.size() == 0 && particleMaterials.device().size_ == 0, "shrink both tables to zero");
    }

    void launchCheckUploadedRows(ParticleMaterialStorage& particleMaterials, cudaStream_t stream)
    {
        const auto fields = particleMaterials.device();
        const auto readOnlyFields = particleMaterials.readOnlyDevice();
        using Density = ParticleMaterial::DensityField;
        const auto densities = ParticleMaterialStorage::FieldView<Density>::fromStorage(particleMaterials);
        const auto readOnlyDensities = ParticleMaterialStorage::ConstFieldView<Density>::fromStorage(particleMaterials);
        static_assert(std::is_same_v<decltype(readOnlyFields.fieldData<Density>()), const Real*>);
        static_assert(std::is_same_v<decltype(readOnlyDensities.data_), const Real*>);
        static_assert(std::is_same_v<decltype(densities.data_), Real*>);
        require(readOnlyFields.fieldData<Density>() == densities.data_ &&
                fields.fieldData<Density>() == readOnlyDensities.data_, "named views borrow the same device column");
        require(fields.size_ == particleMaterials.size(), "device logical row count");
        const unsigned blockCount = static_cast<unsigned>((fields.size_ + 63) / 64);
        markRowsKernel<<<blockCount, 64, 0, stream>>>(fields);
        require(cudaGetLastError() == cudaSuccess, "launch row check");
        particleMaterials.download<ParticleMaterial::YoungModulusField>(stream);
        for (std::size_t row = 0; row < particleMaterials.size(); ++row)
        {
            ParticleMaterial& particleMaterial = particleMaterials.host(row);
            require(particleMaterial.youngModulus() == particleMaterial.density() + row, "GPU row matches host row and index");
            particleMaterial.setYoungModulus(10 * particleMaterial.density());
        }
        particleMaterials.upload<ParticleMaterial::YoungModulusField>(stream);
    }
}

int main()
{
    using namespace fundem;
    const test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();

    HostDeviceStorage<int> indices(2, -1);
    const auto& readOnlyIndices = indices;
    static_assert(std::is_same_v<decltype(indices.device().data_), int*>);
    static_assert(std::is_same_v<decltype(readOnlyIndices.device().data_), const int*>);
    expectBlocked([&] { indices.device(); }, "single values require an initial upload");
    indices.host(0) = 17;
    indices.upload(stream);
    require(indices.hasMatchingCommonRows(stream), "uploaded indices match");
    indices.ensureRowsDevice(5, stream);
    const int changedIndex = 32;
    throwOnCudaError(cudaMemcpyAsync(
        indices.device().data_ + 1, &changedIndex, sizeof(int), cudaMemcpyHostToDevice, stream));
    require(!indices.hasMatchingCommonRows(stream) && indices.size() == 2, "independent device indices");
    indices.download(stream);
    require(indices.size() == 5 && indices.host(0) == 17 && indices.host(1) == 32 && indices.host(4) == -1,
            "download device-only growth");
    indices.resizeRows(1, stream);
    indices.resizeRows(3, stream);
    require(indices.host(1) == -1 && indices.hasMatchingCommonRows(stream), "reset reused device rows");
    indices.removeAt(0);
    expectBlocked([&] { indices.download(stream); }, "single values require upload after removal");
    indices.upload(stream);
    require(readOnlyIndices.device().size_ == 2, "restore layout after removal");

    launchCheckRowGrowthDevice(stream);
    checkRowShrinkDevice(stream);
    launchCheckResizeRows(stream);

    ParticleMaterialStorage emptyParticleMaterials;
    checkNeedsFullUpload(emptyParticleMaterials, stream);
    emptyParticleMaterials.upload(stream);
    require(emptyParticleMaterials.device().size_ == 0, "synchronize empty storage");
    emptyParticleMaterials.download<ParticleMaterial::DensityField>(stream);

    ParticleMaterialStorage particleMaterials(4);
    checkNeedsFullUpload(particleMaterials, stream);
    for (std::size_t row = 0; row < particleMaterials.size(); ++row)
    {
        particleMaterials.host(row) = makeParticleMaterial(row + 1);
    }
    particleMaterials.upload(stream);
    launchCheckUploadedRows(particleMaterials, stream);
    const Real* densityAllocation = particleMaterials.device<ParticleMaterial::DensityField>().data_;

    try
    {
        particleMaterials.removeAt(particleMaterials.size());
        require(false, "reject invalid remove");
    }
    catch (const std::out_of_range&)
    {
        require(particleMaterials.device().size_ == 4, "rejected remove preserves synchronization");
    }

    particleMaterials.removeAt(1);
    checkNeedsFullUpload(particleMaterials, stream);
    particleMaterials.add(makeParticleMaterial(8));
    checkNeedsFullUpload(particleMaterials, stream);
    particleMaterials.upload(stream);
    launchCheckUploadedRows(particleMaterials, stream);

    particleMaterials.removeAt(2);
    particleMaterials.upload(stream);
    require(particleMaterials.device<ParticleMaterial::DensityField>().data_ == densityAllocation,
            "retain capacity after shrinking");
    launchCheckUploadedRows(particleMaterials, stream);
    particleMaterials.add(makeParticleMaterial(12));
    checkNeedsFullUpload(particleMaterials, stream);
    particleMaterials.upload(stream);
    require(particleMaterials.device<ParticleMaterial::DensityField>().data_ == densityAllocation,
            "reuse capacity after adding");
    launchCheckUploadedRows(particleMaterials, stream);

    for (std::size_t row = particleMaterials.size(); row < 1024; ++row)
    {
        particleMaterials.add(makeParticleMaterial(100 + row));
    }
    particleMaterials.upload(stream);
    launchCheckUploadedRows(particleMaterials, stream);

    while (particleMaterials.size() > 0)
    {
        particleMaterials.removeAt(particleMaterials.size() - 1);
    }
    checkNeedsFullUpload(particleMaterials, stream);
    particleMaterials.upload(stream);
    require(particleMaterials.device().size_ == 0, "logical size after removing all rows");
    particleMaterials.add(makeParticleMaterial(25));
    particleMaterials.upload(stream);
    launchCheckUploadedRows(particleMaterials, stream);
}
