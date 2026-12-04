/// @file spatialGridGpu.cu
#include "../CudaTestStream.h"
#include "execution/cpu/contactSearch.h"
#include "execution/cpu/updateParticleGridCellMapping.h"
#include "execution/gpu/updateParticleGridCellMappingKernel.h"
#include "particle/storage/SphereStorage.h"
#include "spatialGrid/storage/GridCellStorage.h"
#include "spatialGrid/storage/SortedGridParticleStorage.h"
#include "spatialGrid/storage/SpatialGridStorage.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace
{
    using namespace fundem;

    static_assert(std::is_same_v<GridCellStorage, HostDeviceStorage<GridCell>>);
    static_assert(std::is_same_v<SortedGridParticleStorage, HostDeviceStorage<SortedGridParticle>>);

    void require(bool success, const char* description)
    {
        if (!success)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }

    void checkCuda(cudaError_t status)
    {
        if (status != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }

    template <class t_exception, class t_operation>
    void requireException(const t_operation& operation, const char* description)
    {
        try
        {
            operation();
        }
        catch (const t_exception&)
        {
            return;
        }
        require(false, description);
    }

    void checkPreparationRequired(const SpatialGridStorage& grid)
    {
        requireException<std::logic_error>([&]
            {
                grid.readOnlyDevice();
            }, "read-only view requires device preparation");
    }

    __global__ void checkSearchCellRangeKernel(int* result)
    {
        int first, last;
        computeSpatialGridSearchCellRange(first, last, 2.5, 1, 1, 5);
        const bool centered = first == 1 && last == 3;
        // The rounded tangent sphere center hashes to cell 5, across the rounded upper bound.
        computeSpatialGridSearchCellRange(first, last, -0.4857142857142857 - (-1), 0.2, 7, 7);
        const bool upperFace = last == 5;
        // The lower endpoint rounds to 14 while the tangent sphere center hashes to cell 13.
        computeSpatialGridSearchCellRange(first, last, -0.24000000000000005 - (-1), 0.2, 25, 25);
        *result = centered && upperFace && first == 13;
    }

    __global__ void checkSparseViewKernel(SpatialGridStorage::SpatialGridView grid, int* result)
    {
        static_assert(std::is_same_v<decltype(grid.cells.get<GridCell::CellHashField>(0)), const std::int64_t&>);
        static_assert(std::is_same_v<
            decltype(grid.sortedParticles.get<SortedGridParticle::ParticleIndexField>(0)), const int&>);
        const auto& gridLevel = grid.gridLevels[0];
        *result = grid.minimumBoundary == Vec3{1, 2, 3} && grid.gridLevelCount == 1 &&
            gridLevel.maximumParticleDiameter == 1 && gridLevel.inverseCellSize == Vec3{1, 1, 1} &&
            gridLevel.cellCountsPerAxis[0] == 2 && gridLevel.cellCountsPerAxis[1] == 2 &&
            gridLevel.cellCountsPerAxis[2] == 2 &&
            gridLevel.sortedParticleRowBegin == 0 && gridLevel.sortedParticleRowEnd == 2 && !gridLevel.isFixedParticleGridLevel &&
            gridLevel.cellRowBegin == 0 && gridLevel.cellRowEnd == 1 && grid.cells.size == 2 && grid.sortedParticles.size == 2 &&
            grid.cells.get<GridCell::CellHashField>(0) == 3 && grid.cells.get<GridCell::CellHashField>(1) == -1 &&
            grid.cells.get<GridCell::SortedParticleRowBeginField>(0) == 0 &&
            grid.cells.get<GridCell::SortedParticleRowEndField>(0) == 2 &&
            grid.sortedParticles.get<SortedGridParticle::CellHashField>(0) == 3 &&
            grid.sortedParticles.get<SortedGridParticle::CellHashField>(1) == 3 &&
            grid.sortedParticles.get<SortedGridParticle::ParticleIndexField>(0) == 0 &&
            grid.sortedParticles.get<SortedGridParticle::ParticleIndexField>(1) == 1;
    }

    __global__ void checkEmptyGridKernel(SpatialGridStorage::SpatialGridView grid, int* result)
    {
        const auto& gridLevel = grid.gridLevels[0];
        *result = grid.minimumBoundary == Vec3::zero() && grid.gridLevelCount == 1 &&
            gridLevel.maximumParticleDiameter == 0 &&
            gridLevel.cellCountsPerAxis[0] == 1 && gridLevel.cellCountsPerAxis[1] == 1 &&
            gridLevel.cellCountsPerAxis[2] == 1 &&
            gridLevel.sortedParticleRowBegin == 0 && gridLevel.sortedParticleRowEnd == 0 && gridLevel.cellRowBegin == 0 && gridLevel.cellRowEnd == 0 &&
            grid.sortedParticles.size == 0 && grid.cells.size == 0;
    }

    __global__ void checkUploadedHostGridKernel(SpatialGridStorage::SpatialGridView grid, int* result)
    {
        const auto& gridLevel = grid.gridLevels[0];
        constexpr int k_lastOccupiedRow = 2;
        *result = gridLevel.cellRowEnd == 3 &&
            grid.cells.get<GridCell::CellHashField>(k_lastOccupiedRow) == 10 &&
            grid.cells.get<GridCell::SortedParticleRowBeginField>(k_lastOccupiedRow) == 2 &&
            grid.cells.get<GridCell::SortedParticleRowEndField>(k_lastOccupiedRow) == 3 &&
            grid.sortedParticles.get<SortedGridParticle::CellHashField>(2) == 10 &&
            grid.sortedParticles.get<SortedGridParticle::ParticleIndexField>(2) == 0;
    }

    bool hasDeviceCheckPassed(const int* deviceResult, cudaStream_t stream)
    {
        int hostResult = 0;
        checkCuda(cudaMemcpyAsync(&hostResult, deviceResult, sizeof(hostResult), cudaMemcpyDeviceToHost, stream));
        checkCuda(cudaStreamSynchronize(stream));
        return hostResult == 1;
    }

    /// Reads one device column into independent test data without changing the grid's host mapping.
    /// @tparam t_field Column to read from the uploaded grid table.
    /// @tparam t_storage Grid cell or sorted particle table.
    template <class t_field, class t_storage>
    auto readDeviceGridColumn(const t_storage& storage, cudaStream_t stream)
    {
        const auto view = storage.template device<t_field>();
        const auto* deviceValues = view.template fieldData<t_field>();
        using Value = std::decay_t<decltype(*deviceValues)>;
        std::vector<Value> hostValues(view.size);
        if (!hostValues.empty())
        {
            checkCuda(cudaMemcpyAsync(hostValues.data(), deviceValues, hostValues.size() * sizeof(Value),
                                      cudaMemcpyDeviceToHost, stream));
            checkCuda(cudaStreamSynchronize(stream));
        }
        return hostValues;
    }

    void checkWideSparseGrid(cudaStream_t stream)
    {
        SphereStorage spheres(6);
        for (std::size_t row = 0; row < spheres.size(); ++row)
        {
            spheres.host<Sphere::RadiusField>(row) = row >= 4 ? 0.032 : 0.0005;
            spheres.host<PointMass::InverseMassField>(row) = 1;
        }
        // GridCell (1296, 1483, 1073) has hash 2^32, which shares all its low 32 bits with cell zero.
        spheres.host(0).setPosition({1.2965, 1.4835, 1.0735});
        spheres.host(1).setPosition({0.0005, 0.0005, 0.0005});
        spheres.host(2).setPosition({1.9995, 1.9995, 1.9995});
        spheres.host(3).setPosition(spheres.host(0).position());
        spheres.upload(stream);
        SpatialGridStorage grid;
        grid.build(spheres, {}, {2, 2, 2});
        launchUpdateParticleGridCellMapping(grid, spheres);
        grid.upload(stream);
        require(grid.readOnlyDevice().cells.size == spheres.size(), "sparse GPU storage reserves one cell row per particle");
        launchUpdateParticleGridCellMapping(grid, spheres, stream);
        const auto initialGrid = grid.readOnlyDevice();
        require(initialGrid.gridLevels[0].cellRowEnd - initialGrid.gridLevels[0].cellRowBegin == 3 &&
                initialGrid.gridLevels[2].cellRowEnd - initialGrid.gridLevels[2].cellRowBegin == 1,
                "GPU separates high-bit keys and merges equal cells");
        const auto cellHashes = readDeviceGridColumn<GridCell::CellHashField>(grid.cells(), stream);
        const auto cellBegins = readDeviceGridColumn<GridCell::SortedParticleRowBeginField>(grid.cells(), stream);
        const auto cellEnds = readDeviceGridColumn<GridCell::SortedParticleRowEndField>(grid.cells(), stream);
        const auto sortedCellHashes = readDeviceGridColumn<SortedGridParticle::CellHashField>(grid.sortedParticles(), stream);
        const auto sortedParticleIndices = readDeviceGridColumn<SortedGridParticle::ParticleIndexField>(
            grid.sortedParticles(), stream);
        const std::int64_t expectedHashes[]{0, 4294967296LL, 7999999999LL};
        const int expectedBegins[]{0, 1, 3};
        const int expectedEnds[]{1, 3, 4};
        const int expectedParticleIndices[]{1, 0, 3, 2};
        for (int cellIndex = 0; cellIndex < 3; ++cellIndex)
        {
            require(cellHashes[cellIndex] == expectedHashes[cellIndex] && cellBegins[cellIndex] == expectedBegins[cellIndex] &&
                    cellEnds[cellIndex] == expectedEnds[cellIndex], "GPU sorts the complete hash into occupied ranges");
            for (int row = expectedBegins[cellIndex]; row < expectedEnds[cellIndex]; ++row)
            {
                require(sortedCellHashes[row] == expectedHashes[cellIndex] && sortedParticleIndices[row] == expectedParticleIndices[row],
                        "wide keys retain stable particle indices after the GPU mapping update");
            }
        }
        const Vec3 farPosition{1, 1, 1};
        const auto countLargeCandidates = [&]
        {
            int count = 0;
            visitGridCandidates(grid, farPosition, [&](int index)
                {
                    count += (index == 5);
                }, 0.032, 2);
            return count;
        };
        const Vec3 largeParticleInverseCellSize = initialGrid.gridLevels[2].inverseCellSize;
        spheres.host(5).setPosition(farPosition);
        spheres.upload<PointMass::PositionField>(stream);
        launchUpdateParticleGridCellMapping(grid, spheres, stream);
        const auto movedGrid = grid.readOnlyDevice();
        const auto& movedGridLevel = movedGrid.gridLevels[2];
        require(movedGrid.gridLevelCount == 3 && movedGridLevel.inverseCellSize == largeParticleInverseCellSize,
                "GPU mapping updates after particle motion retain the grid levels and cell dimensions");
        const auto movedCellHashes = readDeviceGridColumn<GridCell::CellHashField>(grid.cells(), stream);
        const auto movedCellBegins = readDeviceGridColumn<GridCell::SortedParticleRowBeginField>(grid.cells(), stream);
        const auto movedCellEnds = readDeviceGridColumn<GridCell::SortedParticleRowEndField>(grid.cells(), stream);
        const auto movedParticleIndices = readDeviceGridColumn<SortedGridParticle::ParticleIndexField>(
            grid.sortedParticles(), stream);
        const int movedCellRow = movedGridLevel.cellRowBegin + 1;
        const int movedParticleRow = movedGridLevel.sortedParticleRowEnd - 1;
        const auto movedCellHash = computeParticleCellHash(
            farPosition, movedGrid.minimumBoundary, movedGridLevel.inverseCellSize, movedGridLevel.cellCountsPerAxis);
        require(movedGridLevel.cellRowEnd == movedCellRow + 1 && movedCellHashes[movedCellRow] == movedCellHash &&
                movedCellBegins[movedCellRow] == movedParticleRow && movedCellEnds[movedCellRow] == movedParticleRow + 1 &&
                movedParticleIndices[movedParticleRow] == 5,
                "the GPU adds the far particle to the final cell of the large-particle level");
        require(countLargeCandidates() == 0,
                "the GPU update leaves the previous host mapping at the nonzero level offset");

        launchUpdateParticleGridCellMapping(grid, spheres);
        require(grid.cellCount(2) == 2 && countLargeCandidates() == 1 &&
                grid.cells().host(movedCellRow).cellHash() == movedCellHash,
                "the host mapping finds the same far particle in the final cell");
        spheres.host(5).setPosition({});
        launchUpdateParticleGridCellMapping(grid, spheres);
        const auto& vacatedCell = grid.cells().host(movedCellRow);
        require(grid.cellCount(2) == 1 && countLargeCandidates() == 0 &&
                vacatedCell.cellHash() == -1 && vacatedCell.sortedParticleRowBegin() == -1 &&
                vacatedCell.sortedParticleRowEnd() == -1, "the host mapping update clears the vacated sparse cell");
        require(grid.cellCount(0) == 3 && grid.cells().host(2).cellHash() == expectedHashes[2],
                "shrinking the large-particle level preserves the earlier sparse level");

        grid.upload(stream);
        spheres.host(4).setPosition(farPosition);
        spheres.upload<PointMass::PositionField>(stream);
        launchUpdateParticleGridCellMapping(grid, spheres, stream);
        const int firstLargeParticleRow = grid.readOnlyDevice().gridLevels[2].sortedParticleRowBegin;
        const auto splitParticleIndices = readDeviceGridColumn<SortedGridParticle::ParticleIndexField>(
            grid.sortedParticles(), stream);
        require(splitParticleIndices[firstLargeParticleRow] == 5,
                "moving particle 4 places particle 5 first in the large-particle level");

        spheres.host(4).setPosition({});
        spheres.upload<PointMass::PositionField>(stream);
        launchUpdateParticleGridCellMapping(grid, spheres, stream);
        const auto mergedGrid = grid.readOnlyDevice();
        const auto mergedParticleIndices = readDeviceGridColumn<SortedGridParticle::ParticleIndexField>(
            grid.sortedParticles(), stream);
        require(mergedGrid.gridLevels[2].cellRowEnd - mergedGrid.gridLevels[2].cellRowBegin == 1 &&
                mergedParticleIndices[firstLargeParticleRow] == 4 && mergedParticleIndices[firstLargeParticleRow + 1] == 5,
                "rejoining a cell restores particle index order at a nonzero level offset");
    }

    void checkMaximumSparseHash(cudaStream_t stream)
    {
        SphereStorage spheres(2);
        for (std::size_t row = 0; row < spheres.size(); ++row)
        {
            spheres.host<Sphere::RadiusField>(row) = 0x1p-100;
            spheres.host<PointMass::InverseMassField>(row) = 1;
        }
        spheres.host(0).setPosition({4, 4, 4});
        spheres.upload(stream);
        SpatialGridStorage grid;
        grid.build(spheres, {}, {4, 4, 4});
        launchUpdateParticleGridCellMapping(grid, spheres);
        grid.upload(stream);
        launchUpdateParticleGridCellMapping(grid, spheres, stream);
        constexpr std::int64_t k_lastHash = (1LL << 48) - 1;
        const auto initialGrid = grid.readOnlyDevice();
        const auto cellHashes = readDeviceGridColumn<GridCell::CellHashField>(grid.cells(), stream);
        const auto sortedCellHashes = readDeviceGridColumn<SortedGridParticle::CellHashField>(grid.sortedParticles(), stream);
        const auto sortedParticleIndices = readDeviceGridColumn<SortedGridParticle::ParticleIndexField>(
            grid.sortedParticles(), stream);
        require(initialGrid.gridLevels[0].cellRowEnd == 2 && cellHashes.size() == 2 && cellHashes[0] == 0 &&
                cellHashes[1] == k_lastHash && sortedCellHashes[1] == k_lastHash && sortedParticleIndices[1] == 0,
                "the GPU maps the maximum boundary to the final cell of the capped sparse grid");

        const auto countCandidates = [&](const Vec3& position)
        {
            int count = 0;
            visitGridCandidates(grid, position, [&](int)
                {
                    ++count;
                }, 0, 0);
            return count;
        };
        spheres.host(0).setPosition({});
        spheres.upload<PointMass::PositionField>(stream);
        launchUpdateParticleGridCellMapping(grid, spheres, stream);
        const auto movedGrid = grid.readOnlyDevice();
        const auto movedCellHashes = readDeviceGridColumn<GridCell::CellHashField>(grid.cells(), stream);
        const auto movedCellBegins = readDeviceGridColumn<GridCell::SortedParticleRowBeginField>(grid.cells(), stream);
        const auto movedCellEnds = readDeviceGridColumn<GridCell::SortedParticleRowEndField>(grid.cells(), stream);
        const auto movedParticleIndices = readDeviceGridColumn<SortedGridParticle::ParticleIndexField>(
            grid.sortedParticles(), stream);
        require(movedGrid.gridLevels[0].cellRowEnd == 1 && movedCellHashes[0] == 0 && movedCellHashes[1] == -1 &&
                movedCellBegins[0] == 0 && movedCellEnds[0] == 2,
                "moving the far sphere into the first cell shrinks the device range and clears the vacated row");
        require(movedParticleIndices[0] == 0 && movedParticleIndices[1] == 1,
                "merging cells on the GPU orders particles by index after a mapping update");

        require(countCandidates({4, 4, 4}) == 1,
                "the device update preserves host traversal of the previous far cell");

        launchUpdateParticleGridCellMapping(grid, spheres);
        require(countCandidates({}) == 2 && countCandidates({4, 4, 4}) == 0 && grid.cells().host(1).cellHash() == -1,
                "the host mapping finds both particles in the first cell and none in the vacated cell");
    }

    void launchCheckHostDeviceHandoff(int* deviceResult, cudaStream_t stream)
    {
        SphereStorage spheres(3);
        for (int index = 0; index < 3; ++index)
        {
            spheres.host<Sphere::RadiusField>(index) = 0.5;
            spheres.host<PointMass::InverseMassField>(index) = 1;
            spheres.host<PointMass::PositionField>(index) = {10.1 - 5 * index, 0, 0};
        }
        SpatialGridStorage grid;
        grid.build(spheres, {}, {12, 1, 1});
        launchUpdateParticleGridCellMapping(grid, spheres);
        grid.upload(stream);
        checkUploadedHostGridKernel<<<1, 1, 0, stream>>>(grid.readOnlyDevice(), deviceResult);
        checkCuda(cudaGetLastError());
        require(hasDeviceCheckPassed(deviceResult, stream), "GPU reads the cell ranges and particle indices mapped on the host");

        const auto candidateMask = [&](Real position)
        {
            int mask = 0;
            visitGridCandidates(grid, {position, 0, 0}, [&](int index)
                {
                    mask |= 1 << index;
                }, 0.5, 0);
            return mask;
        };
        for (int index = 0; index < 3; ++index)
        {
            spheres.host<PointMass::PositionField>(index) = {0.1, 0, 0};
        }
        spheres.upload(stream);
        launchUpdateParticleGridCellMapping(grid, spheres, stream);
        require(candidateMask(10.1) == 1 && candidateMask(0.1) == 4,
                "the device update preserves host traversal of the first and last occupied cells");
        const auto movedGrid = grid.readOnlyDevice();
        const auto movedCellHashes = readDeviceGridColumn<GridCell::CellHashField>(grid.cells(), stream);
        const auto movedCellBegins = readDeviceGridColumn<GridCell::SortedParticleRowBeginField>(grid.cells(), stream);
        const auto movedCellEnds = readDeviceGridColumn<GridCell::SortedParticleRowEndField>(grid.cells(), stream);
        const auto movedParticleIndices = readDeviceGridColumn<SortedGridParticle::ParticleIndexField>(
            grid.sortedParticles(), stream);
        require(movedGrid.gridLevels[0].cellRowEnd == 1 && movedCellHashes[0] == 0 && movedCellHashes[1] == -1 &&
                movedCellHashes[2] == -1 && movedCellBegins[0] == 0 && movedCellEnds[0] == 3,
                "the GPU replaces the uploaded cell ranges after particle motion");
        require(movedParticleIndices[0] == 0 && movedParticleIndices[1] == 1 && movedParticleIndices[2] == 2,
                "merging cells after a CPU mapping upload uses the original particle index order");

        grid.upload(stream);
        checkUploadedHostGridKernel<<<1, 1, 0, stream>>>(grid.readOnlyDevice(), deviceResult);
        checkCuda(cudaGetLastError());
        require(hasDeviceCheckPassed(deviceResult, stream), "upload restores the previous host rows and occupied cell bounds");

        launchUpdateParticleGridCellMapping(grid, spheres);
        checkPreparationRequired(grid);
        require(candidateMask(10.1) == 0 && candidateMask(0.1) == 7,
                "the updated host mapping finds all particles in the first occupied cell");
        grid.upload(stream);
        const auto uploadedCellHashes = readDeviceGridColumn<GridCell::CellHashField>(grid.cells(), stream);
        const auto uploadedParticleIndices = readDeviceGridColumn<SortedGridParticle::ParticleIndexField>(
            grid.sortedParticles(), stream);
        require(uploadedCellHashes == movedCellHashes && uploadedParticleIndices == movedParticleIndices,
                "the updated host mapping uploads the same cells and particle order");
    }

    void launchCheckReconfiguration(SpatialGridStorage& grid, cudaStream_t stream)
    {
        SphereStorage spheres;
        // Reconfigure the same grid with reused, smaller and larger particle tables.
        for (const int particleCount : {4, 4, 2, 4})
        {
            spheres.resizeHost(particleCount);
            for (int index = 0; index < particleCount; ++index)
            {
                spheres.host<Sphere::RadiusField>(index) = 0.5;
                spheres.host<PointMass::InverseMassField>(index) = 1;
                spheres.host(index).setPosition({particleCount - index - 0.5, 0, 0});
            }
            spheres.upload(stream);
            grid.build(spheres, {}, {static_cast<Real>(particleCount), 1, 1});
            checkPreparationRequired(grid);
            grid.upload(stream);
            const auto view = grid.readOnlyDevice();
            require(view.cells.size == spheres.size() && view.sortedParticles.size == spheres.size() &&
                    view.gridLevels[0].cellRowEnd == 0, "reconfigured device tables start with no occupied cells");
            launchUpdateParticleGridCellMapping(grid, spheres, stream);
            const auto mappedGrid = grid.readOnlyDevice();
            require(mappedGrid.gridLevels[0].cellRowEnd == particleCount,
                    "each reconfigured grid has one occupied cell per particle");
            const auto cellHashes = readDeviceGridColumn<GridCell::CellHashField>(grid.cells(), stream);
            const auto cellBegins = readDeviceGridColumn<GridCell::SortedParticleRowBeginField>(grid.cells(), stream);
            const auto cellEnds = readDeviceGridColumn<GridCell::SortedParticleRowEndField>(grid.cells(), stream);
            const auto sortedCellHashes = readDeviceGridColumn<SortedGridParticle::CellHashField>(grid.sortedParticles(), stream);
            const auto sortedParticleIndices = readDeviceGridColumn<SortedGridParticle::ParticleIndexField>(
                grid.sortedParticles(), stream);
            for (int row = 0; row < particleCount; ++row)
            {
                require(cellHashes[row] == row && cellBegins[row] == row && cellEnds[row] == row + 1 &&
                        sortedCellHashes[row] == row && sortedParticleIndices[row] == particleCount - 1 - row,
                        "the GPU mapping update sorts original particle indices into the reconfigured cell ranges");
            }
        }
    }
}

int main()
{
    using namespace fundem;
    const test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    SphereStorage spheres(2);
    for (std::size_t particleIndex = 0; particleIndex < spheres.size(); ++particleIndex)
    {
        spheres.host<Sphere::RadiusField>(particleIndex) = 0.5;
        spheres.host<PointMass::InverseMassField>(particleIndex) = 1;
    }

    spheres.host(0).setPosition({2.25, 3.25, 3.25});
    spheres.host(1).setPosition({2.75, 3.75, 3.75});
    spheres.upload(stream);
    SpatialGridStorage grid;
    grid.build(spheres, {1, 2, 3}, {3, 4, 5});
    checkPreparationRequired(grid);
    grid.upload(stream);
    const auto sparseView = grid.readOnlyDevice();
    require(sparseView.cells.size == 2 && sparseView.sortedParticles.size == 2, "sparse grid GPU allocation");
    int* deviceResult = nullptr;
    checkCuda(cudaMallocAsync(&deviceResult, sizeof(int), stream));
    require(grid.cellCount() == 0, "sparse cell slots start unoccupied");
    launchUpdateParticleGridCellMapping(grid, spheres, stream);
    checkSparseViewKernel<<<1, 1, 0, stream>>>(grid.readOnlyDevice(), deviceResult);
    checkCuda(cudaGetLastError());
    require(hasDeviceCheckPassed(deviceResult, stream), "read-only view exposes sparse metadata and GPU-updated cell and particle rows");

    grid.upload(stream);
    const auto restoredGrid = grid.readOnlyDevice();
    const auto restoredCellHashes = readDeviceGridColumn<GridCell::CellHashField>(grid.cells(), stream);
    const auto restoredCellBegins = readDeviceGridColumn<GridCell::SortedParticleRowBeginField>(grid.cells(), stream);
    const auto restoredCellEnds = readDeviceGridColumn<GridCell::SortedParticleRowEndField>(grid.cells(), stream);
    const auto restoredParticleCellHashes = readDeviceGridColumn<SortedGridParticle::CellHashField>(
        grid.sortedParticles(), stream);
    require(restoredGrid.gridLevels[0].cellRowBegin == restoredGrid.gridLevels[0].cellRowEnd &&
            restoredCellHashes == std::vector<std::int64_t>{-1, -1} && restoredCellBegins == std::vector<int>{-1, -1} &&
            restoredCellEnds == std::vector<int>{-1, -1} && restoredParticleCellHashes == std::vector<std::int64_t>{-1, -1},
            "upload restores the unoccupied host cell rows and unassigned particle hashes");

    launchUpdateParticleGridCellMapping(grid, spheres, stream);
    checkSparseViewKernel<<<1, 1, 0, stream>>>(grid.readOnlyDevice(), deviceResult);
    checkCuda(cudaGetLastError());
    require(hasDeviceCheckPassed(deviceResult, stream), "the GPU mapping is reproducible after another upload");

    checkSearchCellRangeKernel<<<1, 1, 0, stream>>>(deviceResult);
    checkCuda(cudaGetLastError());
    require(hasDeviceCheckPassed(deviceResult, stream), "centered bounds and rounded tangent grid faces");
    launchCheckHostDeviceHandoff(deviceResult, stream);
    checkWideSparseGrid(stream);
    checkMaximumSparseHash(stream);
    launchCheckReconfiguration(grid, stream);
    SphereStorage emptySpheres;
    emptySpheres.upload(stream);
    grid.build(emptySpheres, {}, {2, 2, 2});
    checkPreparationRequired(grid);
    grid.upload(stream);
    launchUpdateParticleGridCellMapping(grid, emptySpheres, stream);
    checkEmptyGridKernel<<<1, 1, 0, stream>>>(grid.readOnlyDevice(), deviceResult);
    checkCuda(cudaGetLastError());
    require(hasDeviceCheckPassed(deviceResult, stream), "empty grid after reconfiguration");
    checkCuda(cudaFreeAsync(deviceResult, stream));
}
