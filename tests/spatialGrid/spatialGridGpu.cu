/// @file spatialGridGpu.cu
#include "../CudaTestStream.h"
#include "execution/cpu/contactSearch.h"
#include "execution/cpu/updateParticleSpatialGridCellMapping.h"
#include "execution/gpu/updateParticleSpatialGridCellMappingKernel.h"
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

    void checkPreparationRequired(const SpatialGridStorage& spatialGrid)
    {
        requireException<std::logic_error>([&]
            {
                spatialGrid.readOnlyDevice();
            }, "read-only view requires device preparation");
    }

    __global__ void checkSpatialCellSearchRangeKernel(int* result)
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

    __global__ void checkSparseViewKernel(SpatialGridStorage::SpatialGridView spatialGridView, int* result)
    {
        static_assert(
            std::is_same_v<decltype(spatialGridView.cells_.get<GridCell::CellHashField>(0)), const std::int64_t&>);
        static_assert(std::is_same_v<
            decltype(spatialGridView.sortedParticles_.get<SortedGridParticle::ParticleIndexField>(0)), const int&>);
        const auto& spatialGridLevel = spatialGridView.gridLevels_[0];
        *result = spatialGridView.minimumBoundary_ == Vec3{1, 2, 3} && spatialGridView.gridLevelCount_ == 1 &&
                  spatialGridLevel.maximumParticleDiameter_ == 1 &&
                  spatialGridLevel.inverseCellSize_ == Vec3{1, 1, 1} && spatialGridLevel.cellCountsPerAxis_[0] == 2 &&
                  spatialGridLevel.cellCountsPerAxis_[1] == 2 && spatialGridLevel.cellCountsPerAxis_[2] == 2 &&
                  spatialGridLevel.sortedParticleRowBegin_ == 0 && spatialGridLevel.sortedParticleRowEnd_ == 2 &&
                  !spatialGridLevel.isFixedParticleGridLevel_ && spatialGridLevel.cellRowBegin_ == 0 &&
                  spatialGridView.occupiedSpatialCellCounts_[0] == 1 && spatialGridView.cells_.size_ == 2 &&
                  spatialGridView.sortedParticles_.size_ == 2 &&
                  spatialGridView.cells_.get<GridCell::CellHashField>(0) == 3 &&
                  spatialGridView.cells_.get<GridCell::CellHashField>(1) == -1 &&
                  spatialGridView.cells_.get<GridCell::SortedParticleRowBeginField>(0) == 0 &&
                  spatialGridView.cells_.get<GridCell::SortedParticleRowEndField>(0) == 2 &&
                  spatialGridView.sortedParticles_.get<SortedGridParticle::CellHashField>(0) == 3 &&
                  spatialGridView.sortedParticles_.get<SortedGridParticle::CellHashField>(1) == 3 &&
                  spatialGridView.sortedParticles_.get<SortedGridParticle::ParticleIndexField>(0) == 0 &&
                  spatialGridView.sortedParticles_.get<SortedGridParticle::ParticleIndexField>(1) == 1;
    }

    __global__ void checkEmptySpatialGridKernel(SpatialGridStorage::SpatialGridView spatialGridView, int* result)
    {
        const auto& spatialGridLevel = spatialGridView.gridLevels_[0];
        *result = spatialGridView.minimumBoundary_ == Vec3::zero() && spatialGridView.gridLevelCount_ == 1 &&
                  spatialGridLevel.maximumParticleDiameter_ == 0 && spatialGridLevel.cellCountsPerAxis_[0] == 1 &&
                  spatialGridLevel.cellCountsPerAxis_[1] == 1 && spatialGridLevel.cellCountsPerAxis_[2] == 1 &&
                  spatialGridLevel.sortedParticleRowBegin_ == 0 && spatialGridLevel.sortedParticleRowEnd_ == 0 &&
                  spatialGridLevel.cellRowBegin_ == 0 && spatialGridView.occupiedSpatialCellCounts_[0] == 0 &&
                  spatialGridView.sortedParticles_.size_ == 0 && spatialGridView.cells_.size_ == 0;
    }

    __global__ void checkUploadedSpatialGridKernel(SpatialGridStorage::SpatialGridView spatialGridView, int* result)
    {
        constexpr int k_lastOccupiedRow = 2;
        *result = spatialGridView.occupiedSpatialCellCounts_[0] == 3 &&
            spatialGridView.cells_.get<GridCell::CellHashField>(k_lastOccupiedRow) == 10 &&
            spatialGridView.cells_.get<GridCell::SortedParticleRowBeginField>(k_lastOccupiedRow) == 2 &&
            spatialGridView.cells_.get<GridCell::SortedParticleRowEndField>(k_lastOccupiedRow) == 3 &&
            spatialGridView.sortedParticles_.get<SortedGridParticle::CellHashField>(2) == 10 &&
            spatialGridView.sortedParticles_.get<SortedGridParticle::ParticleIndexField>(2) == 0;
    }

    bool hasCheckPassedDevice(const int* deviceResult, cudaStream_t stream)
    {
        int hostResult = 0;
        checkCuda(cudaMemcpyAsync(&hostResult, deviceResult, sizeof(hostResult), cudaMemcpyDeviceToHost, stream));
        checkCuda(cudaStreamSynchronize(stream));
        return hostResult == 1;
    }

    /// Reads the live per-level device counts without updating the independent CPU mapping.
    std::vector<int> readOccupiedSpatialCellCounts(
        const SpatialGridStorage::SpatialGridView& spatialGridView, cudaStream_t stream)
    {
        std::vector<int> counts(spatialGridView.gridLevelCount_);
        checkCuda(cudaMemcpyAsync(counts.data(), spatialGridView.occupiedSpatialCellCounts_,
                                  counts.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
        checkCuda(cudaStreamSynchronize(stream));
        return counts;
    }

    /// Reads one device column into independent test data without changing the grid's host mapping.
    /// @tparam t_field Column to read from the uploaded grid table.
    /// @tparam t_storage Grid cell or sorted particle table.
    template <class t_field, class t_storage>
    auto readSpatialGridColumnDevice(const t_storage& storage, cudaStream_t stream)
    {
        const auto view = storage.template device<t_field>();
        const auto* deviceValues = view.template fieldData<t_field>();
        using Value = std::decay_t<decltype(*deviceValues)>;
        std::vector<Value> hostValues(view.size_);
        if (!hostValues.empty())
        {
            checkCuda(cudaMemcpyAsync(hostValues.data(), deviceValues, hostValues.size() * sizeof(Value),
                                      cudaMemcpyDeviceToHost, stream));
            checkCuda(cudaStreamSynchronize(stream));
        }
        return hostValues;
    }

    void checkWideSparseSpatialGrid(cudaStream_t stream)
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
        SpatialGridStorage spatialGrid;
        spatialGrid.build(spheres, {}, {2, 2, 2});
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        spatialGrid.upload(stream);
        require(spatialGrid.readOnlyDevice().cells_.size_ == spheres.size(),
                "sparse GPU storage reserves one cell row per particle");
        const auto initialSpatialGridView = spatialGrid.readOnlyDevice();
        cudaGraph_t mappingGraph{};
        cudaGraphExec_t mappingExecution{};
        checkCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres, stream);
        checkCuda(cudaStreamEndCapture(stream, &mappingGraph));
        std::size_t nodeCount = 0;
        checkCuda(cudaGraphGetNodes(mappingGraph, nullptr, &nodeCount));
        std::vector<cudaGraphNode_t> nodes(nodeCount);
        checkCuda(cudaGraphGetNodes(mappingGraph, nodes.data(), &nodeCount));
        for (auto node : nodes)
        {
            cudaGraphNodeType type{};
            checkCuda(cudaGraphNodeGetType(node, &type));
            require(type == cudaGraphNodeTypeKernel || type == cudaGraphNodeTypeMemset ||
                        type == cudaGraphNodeTypeEmpty || type == cudaGraphNodeTypeMemcpy,
                    "captured grid mapping requires no allocation or host nodes");
        }
        checkCuda(cudaGraphInstantiateWithFlags(&mappingExecution, mappingGraph, 0));
        checkCuda(cudaGraphDestroy(mappingGraph));
        checkCuda(cudaGraphLaunch(mappingExecution, stream));
        require(readOccupiedSpatialCellCounts(initialSpatialGridView, stream) == std::vector<int>{3, 0, 1},
                "GPU separates high-bit keys, skips an empty level and merges equal cells");
        const auto spatialCellHashes =
            readSpatialGridColumnDevice<GridCell::CellHashField>(spatialGrid.cells(), stream);
        const auto spatialCellParticleRowBegins =
            readSpatialGridColumnDevice<GridCell::SortedParticleRowBeginField>(spatialGrid.cells(), stream);
        const auto spatialCellParticleRowEnds =
            readSpatialGridColumnDevice<GridCell::SortedParticleRowEndField>(spatialGrid.cells(), stream);
        const auto sortedSpatialCellHashes =
            readSpatialGridColumnDevice<SortedGridParticle::CellHashField>(spatialGrid.sortedParticles(), stream);
        const auto sortedParticleIndices = readSpatialGridColumnDevice<SortedGridParticle::ParticleIndexField>(
            spatialGrid.sortedParticles(), stream);
        const std::int64_t expectedHashes[]{0, 4294967296LL, 7999999999LL};
        const int expectedBegins[]{0, 1, 3};
        const int expectedEnds[]{1, 3, 4};
        const int expectedParticleIndices[]{1, 0, 3, 2};
        for (int spatialCellIndex = 0; spatialCellIndex < 3; ++spatialCellIndex)
        {
            require(spatialCellHashes[spatialCellIndex] == expectedHashes[spatialCellIndex] &&
                        spatialCellParticleRowBegins[spatialCellIndex] == expectedBegins[spatialCellIndex] &&
                        spatialCellParticleRowEnds[spatialCellIndex] == expectedEnds[spatialCellIndex],
                    "GPU sorts the complete hash into occupied ranges");
            for (int row = expectedBegins[spatialCellIndex]; row < expectedEnds[spatialCellIndex]; ++row)
            {
                require(sortedSpatialCellHashes[row] == expectedHashes[spatialCellIndex] &&
                            sortedParticleIndices[row] == expectedParticleIndices[row],
                        "wide keys retain stable particle indices after the GPU mapping update");
            }
        }
        const Vec3 farPosition{1, 1, 1};
        const auto countLargeCandidates = [&]
        {
            int count = 0;
            visitGridCandidates(spatialGrid, farPosition, [&](int index)
                {
                    count += (index == 5);
                }, 0.032, 2);
            return count;
        };
        const Vec3 largeParticleInverseSpatialCellSize = initialSpatialGridView.gridLevels_[2].inverseCellSize_;
        spheres.host(5).setPosition(farPosition);
        spheres.upload<PointMass::PositionField>(stream);
        checkCuda(cudaGraphLaunch(mappingExecution, stream));
        checkCuda(cudaGraphExecDestroy(mappingExecution));
        const auto movedSpatialGridView = spatialGrid.readOnlyDevice();
        const auto& movedSpatialGridLevel = movedSpatialGridView.gridLevels_[2];
        require(movedSpatialGridView.gridLevelCount_ == 3 &&
                    movedSpatialGridLevel.inverseCellSize_ == largeParticleInverseSpatialCellSize,
                "GPU mapping updates after particle motion retain the grid levels and cell dimensions");
        const auto movedSpatialCellHashes =
            readSpatialGridColumnDevice<GridCell::CellHashField>(spatialGrid.cells(), stream);
        const auto movedSpatialCellParticleRowBegins =
            readSpatialGridColumnDevice<GridCell::SortedParticleRowBeginField>(spatialGrid.cells(), stream);
        const auto movedSpatialCellParticleRowEnds =
            readSpatialGridColumnDevice<GridCell::SortedParticleRowEndField>(spatialGrid.cells(), stream);
        const auto movedParticleIndices = readSpatialGridColumnDevice<SortedGridParticle::ParticleIndexField>(
            spatialGrid.sortedParticles(), stream);
        const int movedSpatialCellRow = movedSpatialGridLevel.cellRowBegin_ + 1;
        const int movedParticleRow = movedSpatialGridLevel.sortedParticleRowEnd_ - 1;
        const auto movedSpatialCellHash = computeParticleSpatialCellHash(farPosition,
                                                                         movedSpatialGridView.minimumBoundary_,
                                                                         movedSpatialGridLevel.inverseCellSize_,
                                                                         movedSpatialGridLevel.cellCountsPerAxis_);
        require(readOccupiedSpatialCellCounts(initialSpatialGridView, stream) == std::vector<int>{3, 0, 2} &&
                    spatialGrid.cellCount(2) == 1 &&
                    movedSpatialCellHashes[movedSpatialCellRow] == movedSpatialCellHash &&
                    movedSpatialCellParticleRowBegins[movedSpatialCellRow] == movedParticleRow &&
                    movedSpatialCellParticleRowEnds[movedSpatialCellRow] == movedParticleRow + 1 &&
                    movedParticleIndices[movedParticleRow] == 5,
                "the GPU adds the far particle to the final cell of the large-particle level");
        require(countLargeCandidates() == 0,
                "the GPU update leaves the previous host mapping at the nonzero level offset");

        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        require(spatialGrid.cellCount(2) == 2 && countLargeCandidates() == 1 &&
                spatialGrid.cells().host(movedSpatialCellRow).cellHash() == movedSpatialCellHash,
                "the host mapping finds the same far particle in the final cell");
        spheres.host(5).setPosition({});
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        const auto& vacatedSpatialCellRow = spatialGrid.cells().host(movedSpatialCellRow);
        require(spatialGrid.cellCount(2) == 1 && countLargeCandidates() == 0 &&
                    vacatedSpatialCellRow.cellHash() == -1 && vacatedSpatialCellRow.sortedParticleRowBegin() == -1 &&
                    vacatedSpatialCellRow.sortedParticleRowEnd() == -1,
                "the host mapping update clears the vacated sparse cell");
        require(spatialGrid.cellCount(0) == 3 && spatialGrid.cells().host(2).cellHash() == expectedHashes[2],
                "shrinking the large-particle level preserves the earlier sparse level");

        spatialGrid.upload(stream);
        spheres.host(4).setPosition(farPosition);
        spheres.upload<PointMass::PositionField>(stream);
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres, stream);
        const int firstLargeParticleRow = spatialGrid.readOnlyDevice().gridLevels_[2].sortedParticleRowBegin_;
        const auto splitParticleIndices = readSpatialGridColumnDevice<SortedGridParticle::ParticleIndexField>(
            spatialGrid.sortedParticles(), stream);
        require(splitParticleIndices[firstLargeParticleRow] == 5,
                "moving particle 4 places particle 5 first in the large-particle level");

        spheres.host(4).setPosition({});
        spheres.upload<PointMass::PositionField>(stream);
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres, stream);
        const auto mergedSpatialGridView = spatialGrid.readOnlyDevice();
        const auto mergedParticleIndices = readSpatialGridColumnDevice<SortedGridParticle::ParticleIndexField>(
            spatialGrid.sortedParticles(), stream);
        require(readOccupiedSpatialCellCounts(mergedSpatialGridView, stream)[2] == 1 &&
                    mergedParticleIndices[firstLargeParticleRow] == 4 &&
                    mergedParticleIndices[firstLargeParticleRow + 1] == 5,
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
        SpatialGridStorage spatialGrid;
        spatialGrid.build(spheres, {}, {4, 4, 4});
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        spatialGrid.upload(stream);
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres, stream);
        constexpr std::int64_t k_lastHash = (1LL << 48) - 1;
        const auto initialSpatialGridView = spatialGrid.readOnlyDevice();
        const auto spatialCellHashes =
            readSpatialGridColumnDevice<GridCell::CellHashField>(spatialGrid.cells(), stream);
        const auto sortedSpatialCellHashes =
            readSpatialGridColumnDevice<SortedGridParticle::CellHashField>(spatialGrid.sortedParticles(), stream);
        const auto sortedParticleIndices = readSpatialGridColumnDevice<SortedGridParticle::ParticleIndexField>(
            spatialGrid.sortedParticles(), stream);
        require(readOccupiedSpatialCellCounts(initialSpatialGridView, stream)[0] == 2 &&
                    spatialCellHashes.size() == 2 &&
                    spatialCellHashes[0] == 0 && spatialCellHashes[1] == k_lastHash &&
                    sortedSpatialCellHashes[1] == k_lastHash && sortedParticleIndices[1] == 0,
                "the GPU maps the maximum boundary to the final cell of the capped sparse grid");

        const auto countCandidates = [&](const Vec3& position)
        {
            int count = 0;
            visitGridCandidates(spatialGrid, position, [&](int)
                {
                    ++count;
                }, 0, 0);
            return count;
        };
        spheres.host(0).setPosition({});
        spheres.upload<PointMass::PositionField>(stream);
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres, stream);
        const auto movedSpatialGridView = spatialGrid.readOnlyDevice();
        const auto movedSpatialCellHashes =
            readSpatialGridColumnDevice<GridCell::CellHashField>(spatialGrid.cells(), stream);
        const auto movedSpatialCellParticleRowBegins =
            readSpatialGridColumnDevice<GridCell::SortedParticleRowBeginField>(spatialGrid.cells(), stream);
        const auto movedSpatialCellParticleRowEnds =
            readSpatialGridColumnDevice<GridCell::SortedParticleRowEndField>(spatialGrid.cells(), stream);
        const auto movedParticleIndices = readSpatialGridColumnDevice<SortedGridParticle::ParticleIndexField>(
            spatialGrid.sortedParticles(), stream);
        require(readOccupiedSpatialCellCounts(movedSpatialGridView, stream)[0] == 1 &&
                    movedSpatialCellHashes[0] == 0 &&
                    movedSpatialCellHashes[1] == -1 && movedSpatialCellParticleRowBegins[0] == 0 &&
                    movedSpatialCellParticleRowEnds[0] == 2,
                "moving the far sphere into the first cell shrinks the device range and clears the vacated row");
        require(movedParticleIndices[0] == 0 && movedParticleIndices[1] == 1,
                "merging cells on the GPU orders particles by index after a mapping update");

        require(countCandidates({4, 4, 4}) == 1,
                "the device update preserves host traversal of the previous far cell");

        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        require(countCandidates({}) == 2 && countCandidates({4, 4, 4}) == 0 &&
                    spatialGrid.cells().host(1).cellHash() == -1,
                "the host mapping finds both particles in the first cell and none in the vacated cell");
    }

    void launchCheckHandoffHostToDevice(int* deviceResult, cudaStream_t stream)
    {
        SphereStorage spheres(3);
        for (int index = 0; index < 3; ++index)
        {
            spheres.host<Sphere::RadiusField>(index) = 0.5;
            spheres.host<PointMass::InverseMassField>(index) = 1;
            spheres.host<PointMass::PositionField>(index) = {10.1 - 5 * index, 0, 0};
        }
        SpatialGridStorage spatialGrid;
        spatialGrid.build(spheres, {}, {12, 1, 1});
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        spatialGrid.upload(stream);
        checkUploadedSpatialGridKernel<<<1, 1, 0, stream>>>(spatialGrid.readOnlyDevice(), deviceResult);
        checkCuda(cudaGetLastError());
        require(hasCheckPassedDevice(deviceResult, stream), "GPU reads the cell ranges and particle indices mapped on the host");

        const auto candidateMask = [&](Real position)
        {
            int mask = 0;
            visitGridCandidates(spatialGrid, {position, 0, 0}, [&](int index)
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
        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres, stream);
        require(candidateMask(10.1) == 1 && candidateMask(0.1) == 4,
                "the device update preserves host traversal of the first and last occupied cells");
        const auto movedSpatialGridView = spatialGrid.readOnlyDevice();
        const auto movedSpatialCellHashes =
            readSpatialGridColumnDevice<GridCell::CellHashField>(spatialGrid.cells(), stream);
        const auto movedSpatialCellParticleRowBegins =
            readSpatialGridColumnDevice<GridCell::SortedParticleRowBeginField>(spatialGrid.cells(), stream);
        const auto movedSpatialCellParticleRowEnds =
            readSpatialGridColumnDevice<GridCell::SortedParticleRowEndField>(spatialGrid.cells(), stream);
        const auto movedParticleIndices = readSpatialGridColumnDevice<SortedGridParticle::ParticleIndexField>(
            spatialGrid.sortedParticles(), stream);
        require(readOccupiedSpatialCellCounts(movedSpatialGridView, stream)[0] == 1 &&
                    movedSpatialCellHashes[0] == 0 &&
                    movedSpatialCellHashes[1] == -1 && movedSpatialCellHashes[2] == -1 &&
                    movedSpatialCellParticleRowBegins[0] == 0 && movedSpatialCellParticleRowEnds[0] == 3,
                "the GPU replaces the uploaded cell ranges after particle motion");
        require(movedParticleIndices[0] == 0 && movedParticleIndices[1] == 1 && movedParticleIndices[2] == 2,
                "merging cells after a CPU mapping upload uses the original particle index order");

        spatialGrid.upload(stream);
        checkUploadedSpatialGridKernel<<<1, 1, 0, stream>>>(spatialGrid.readOnlyDevice(), deviceResult);
        checkCuda(cudaGetLastError());
        require(hasCheckPassedDevice(deviceResult, stream), "upload restores the previous host rows and occupied cell bounds");

        launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres);
        checkPreparationRequired(spatialGrid);
        require(candidateMask(10.1) == 0 && candidateMask(0.1) == 7,
                "the updated host mapping finds all particles in the first occupied cell");
        spatialGrid.upload(stream);
        const auto uploadedSpatialCellHashes =
            readSpatialGridColumnDevice<GridCell::CellHashField>(spatialGrid.cells(), stream);
        const auto uploadedParticleIndices = readSpatialGridColumnDevice<SortedGridParticle::ParticleIndexField>(
            spatialGrid.sortedParticles(), stream);
        require(uploadedSpatialCellHashes == movedSpatialCellHashes && uploadedParticleIndices == movedParticleIndices,
                "the updated host mapping uploads the same cells and particle order");
    }

    void launchCheckReconfiguration(SpatialGridStorage& spatialGrid, cudaStream_t stream)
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
            spatialGrid.build(spheres, {}, {static_cast<Real>(particleCount), 1, 1});
            checkPreparationRequired(spatialGrid);
            spatialGrid.upload(stream);
            const auto view = spatialGrid.readOnlyDevice();
            require(view.cells_.size_ == spheres.size() && view.sortedParticles_.size_ == spheres.size() &&
                    readOccupiedSpatialCellCounts(view, stream)[0] == 0,
                    "reconfigured device tables start with no occupied cells");
            launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres, stream);
            const auto mappedSpatialGridView = spatialGrid.readOnlyDevice();
            require(readOccupiedSpatialCellCounts(mappedSpatialGridView, stream)[0] == particleCount,
                    "each reconfigured grid has one occupied cell per particle");
            const auto spatialCellHashes =
                readSpatialGridColumnDevice<GridCell::CellHashField>(spatialGrid.cells(), stream);
            const auto spatialCellParticleRowBegins =
                readSpatialGridColumnDevice<GridCell::SortedParticleRowBeginField>(spatialGrid.cells(), stream);
            const auto spatialCellParticleRowEnds =
                readSpatialGridColumnDevice<GridCell::SortedParticleRowEndField>(spatialGrid.cells(), stream);
            const auto sortedSpatialCellHashes =
                readSpatialGridColumnDevice<SortedGridParticle::CellHashField>(spatialGrid.sortedParticles(), stream);
            const auto sortedParticleIndices = readSpatialGridColumnDevice<SortedGridParticle::ParticleIndexField>(
                spatialGrid.sortedParticles(), stream);
            for (int row = 0; row < particleCount; ++row)
            {
                require(spatialCellHashes[row] == row && spatialCellParticleRowBegins[row] == row &&
                            spatialCellParticleRowEnds[row] == row + 1 && sortedSpatialCellHashes[row] == row &&
                            sortedParticleIndices[row] == particleCount - 1 - row,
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
    SpatialGridStorage spatialGrid;
    spatialGrid.build(spheres, {1, 2, 3}, {3, 4, 5});
    checkPreparationRequired(spatialGrid);
    spatialGrid.upload(stream);
    const auto sparseView = spatialGrid.readOnlyDevice();
    require(sparseView.cells_.size_ == 2 && sparseView.sortedParticles_.size_ == 2, "sparse grid GPU allocation");
    int* deviceResult = nullptr;
    checkCuda(cudaMallocAsync(&deviceResult, sizeof(int), stream));
    require(spatialGrid.cellCount() == 0, "sparse cell slots start unoccupied");
    launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres, stream);
    checkSparseViewKernel<<<1, 1, 0, stream>>>(spatialGrid.readOnlyDevice(), deviceResult);
    checkCuda(cudaGetLastError());
    require(hasCheckPassedDevice(deviceResult, stream), "read-only view exposes sparse metadata and GPU-updated cell and particle rows");

    spatialGrid.upload(stream);
    const auto restoredSpatialGridView = spatialGrid.readOnlyDevice();
    const auto restoredSpatialCellHashes =
        readSpatialGridColumnDevice<GridCell::CellHashField>(spatialGrid.cells(), stream);
    const auto restoredSpatialCellParticleRowBegins =
        readSpatialGridColumnDevice<GridCell::SortedParticleRowBeginField>(spatialGrid.cells(), stream);
    const auto restoredSpatialCellParticleRowEnds =
        readSpatialGridColumnDevice<GridCell::SortedParticleRowEndField>(spatialGrid.cells(), stream);
    const auto restoredParticleSpatialCellHashes = readSpatialGridColumnDevice<SortedGridParticle::CellHashField>(
        spatialGrid.sortedParticles(), stream);
    require(readOccupiedSpatialCellCounts(restoredSpatialGridView, stream)[0] == 0 &&
                restoredSpatialCellHashes == std::vector<std::int64_t>{-1, -1} &&
                restoredSpatialCellParticleRowBegins == std::vector<int>{-1, -1} &&
                restoredSpatialCellParticleRowEnds == std::vector<int>{-1, -1} &&
                restoredParticleSpatialCellHashes == std::vector<std::int64_t>{-1, -1},
            "upload restores the unoccupied host cell rows and unassigned particle hashes");

    launchUpdateParticleSpatialGridCellMapping(spatialGrid, spheres, stream);
    checkSparseViewKernel<<<1, 1, 0, stream>>>(spatialGrid.readOnlyDevice(), deviceResult);
    checkCuda(cudaGetLastError());
    require(hasCheckPassedDevice(deviceResult, stream), "the GPU mapping is reproducible after another upload");

    checkSpatialCellSearchRangeKernel<<<1, 1, 0, stream>>>(deviceResult);
    checkCuda(cudaGetLastError());
    require(hasCheckPassedDevice(deviceResult, stream), "centered bounds and rounded tangent grid faces");
    launchCheckHandoffHostToDevice(deviceResult, stream);
    checkWideSparseSpatialGrid(stream);
    checkMaximumSparseHash(stream);
    launchCheckReconfiguration(spatialGrid, stream);
    SphereStorage emptySpheres;
    emptySpheres.upload(stream);
    spatialGrid.build(emptySpheres, {}, {2, 2, 2});
    checkPreparationRequired(spatialGrid);
    spatialGrid.upload(stream);
    launchUpdateParticleSpatialGridCellMapping(spatialGrid, emptySpheres, stream);
    checkEmptySpatialGridKernel<<<1, 1, 0, stream>>>(spatialGrid.readOnlyDevice(), deviceResult);
    checkCuda(cudaGetLastError());
    require(hasCheckPassedDevice(deviceResult, stream), "empty grid after reconfiguration");
    checkCuda(cudaFreeAsync(deviceResult, stream));
}
