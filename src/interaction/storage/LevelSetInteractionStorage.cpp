/// @file LevelSetInteractionStorage.cpp
#include "LevelSetInteractionStorage.h"

#include "geometry/storage/GeometryStorage.h"

#if FUNDEMGAMMA_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace fundem
{
#if FUNDEMGAMMA_HAS_CUDA
    void LevelSetInteractionStorage::upload(cudaStream_t stream)
    {
        const auto nodeCount = globalSurfaceNodes_.size();
        if (nodeContactRanges_.size() != nodeCount || contactHistoryRanges_.size() != nodeCount)
        {
            throw std::invalid_argument("Level-set contact and history ranges must have one row per surface node.");
        }
        if (!particleNeighborRanges_.canGrowTo(particleNeighborRanges_.size()) ||
            !nodeContactRanges_.canGrowTo(nodeCount) || !contactHistoryRanges_.canGrowTo(nodeCount))
        {
            throw std::invalid_argument("Uploading level-set ranges would discard existing device rows.");
        }
        if (!particleNeighborRanges_.hasMatchingCommonRows(stream))
        {
            throw std::invalid_argument("Level-set neighbor range values differ between host and device.");
        }
        if (!nodeContactRanges_.hasMatchingCommonRows(stream))
        {
            throw std::invalid_argument("Level-set node contact range values differ between host and device.");
        }
        if (!contactHistoryRanges_.hasMatchingCommonRows(stream))
        {
            throw std::invalid_argument("Level-set node history range values differ between host and device.");
        }

        nodeContactRanges_.upload(stream);
        contacts_.upload(stream);
        contactHistoryRanges_.upload(stream);
        contactHistories_.upload(stream);
        bonds_.upload(stream);
        globalSurfaceNodes_.upload(stream);
        particleNeighborRanges_.upload(stream);
        particleNeighbors_.upload(stream);
    }

    void LevelSetInteractionStorage::download(cudaStream_t stream)
    {
        nodeContactRanges_.download(stream);
        contacts_.download(stream);
        contactHistoryRanges_.download(stream);
        contactHistories_.download(stream);
        bonds_.download(stream);
        globalSurfaceNodes_.download(stream);
        particleNeighborRanges_.download(stream);
        particleNeighbors_.download(stream);
    }

    int LevelSetInteractionStorage::downloadParticleNeighborCount(cudaStream_t stream)
    {
        const int activeNeighborCount = readDeviceRangeCount(particleNeighborRanges_, stream);
        particleNeighbors_.ensureDeviceRows(static_cast<std::size_t>(activeNeighborCount), stream);
        return activeNeighborCount;
    }

    int LevelSetInteractionStorage::downloadContactCount(cudaStream_t stream)
    {
        const int activeContactCount = readDeviceRangeCount(nodeContactRanges_, stream);
        contacts_.ensureDeviceRows(static_cast<std::size_t>(activeContactCount), stream);
        return activeContactCount;
    }

    void LevelSetInteractionStorage::captureContactHistory(cudaStream_t stream)
    {
        captureContactHistory(static_cast<std::size_t>(readDeviceRangeCount(nodeContactRanges_, stream)), stream);
    }

    void LevelSetInteractionStorage::captureContactHistory(std::size_t activeContactCount, cudaStream_t stream)
    {
        const auto currentContactRangeOffsetEnds = nodeContactRanges_.device<NeighborRange::EndOffsetField>();
        if (activeContactCount > 0 && activeContactCount > contacts_.device().size)
        {
            throw std::out_of_range("Scanned contact count exceeds the available device contacts.");
        }
        contactHistories_.ensureDeviceRows(activeContactCount, stream);
        contactHistoryRanges_.ensureDeviceRows(currentContactRangeOffsetEnds.size, stream);

        const auto copyRows = [stream](auto destination, auto source, std::size_t rowCount)
        {
            static_assert(std::is_same_v<decltype(destination.data), decltype(source.data)>);
            const cudaError_t status = cudaMemcpyAsync(destination.data, source.data, rowCount * sizeof(*source.data),
                                                       cudaMemcpyDeviceToDevice, stream);
            if (status != cudaSuccess)
            {
                throw std::runtime_error(cudaGetErrorString(status));
            }
        };
        if (activeContactCount > 0)
        {
            using History = LevelSetContactHistory;
            using Current = LevelSetContact;
            copyRows(contactHistories_.device<History::SlaveParticleIndexField>(),
                     contacts_.device<Current::SlaveParticleIndexField>(), activeContactCount);
            copyRows(contactHistories_.device<History::TangentialSpringDeformationField>(),
                     contacts_.device<Current::TangentialSpringDeformationField>(), activeContactCount);
        }
        if (currentContactRangeOffsetEnds.size > 0)
        {
            copyRows(contactHistoryRanges_.device<ContactHistoryRange::EndOffsetField>(), currentContactRangeOffsetEnds, currentContactRangeOffsetEnds.size);
            const cudaError_t status = cudaStreamSynchronize(stream);
            if (status != cudaSuccess)
            {
                throw std::runtime_error(cudaGetErrorString(status));
            }
        }
        contactHistories_.resizeDeviceRows(activeContactCount, stream);
        contactHistoryRanges_.resizeDeviceRows(currentContactRangeOffsetEnds.size, stream);
    }
#endif

    NeighborRangeStorage& LevelSetInteractionStorage::nodeContactRanges() noexcept
    {
        return nodeContactRanges_;
    }

    const NeighborRangeStorage& LevelSetInteractionStorage::nodeContactRanges() const noexcept
    {
        return nodeContactRanges_;
    }

    LevelSetContactStorage& LevelSetInteractionStorage::contacts() noexcept
    {
        return contacts_;
    }

    const LevelSetContactStorage& LevelSetInteractionStorage::contacts() const noexcept
    {
        return contacts_;
    }

    ContactHistoryRangeStorage& LevelSetInteractionStorage::contactHistoryRanges() noexcept
    {
        return contactHistoryRanges_;
    }

    const ContactHistoryRangeStorage& LevelSetInteractionStorage::contactHistoryRanges() const noexcept
    {
        return contactHistoryRanges_;
    }

    LevelSetContactHistoryStorage& LevelSetInteractionStorage::contactHistories() noexcept
    {
        return contactHistories_;
    }

    const LevelSetContactHistoryStorage& LevelSetInteractionStorage::contactHistories() const noexcept
    {
        return contactHistories_;
    }

    BondStorage& LevelSetInteractionStorage::bonds() noexcept
    {
        return bonds_;
    }

    const BondStorage& LevelSetInteractionStorage::bonds() const noexcept
    {
        return bonds_;
    }

    GlobalSurfaceNodeStorage& LevelSetInteractionStorage::globalSurfaceNodes() noexcept
    {
        return globalSurfaceNodes_;
    }

    const GlobalSurfaceNodeStorage& LevelSetInteractionStorage::globalSurfaceNodes() const noexcept
    {
        return globalSurfaceNodes_;
    }

    NeighborRangeStorage& LevelSetInteractionStorage::particleNeighborRanges() noexcept
    {
        return particleNeighborRanges_;
    }

    const NeighborRangeStorage& LevelSetInteractionStorage::particleNeighborRanges() const noexcept
    {
        return particleNeighborRanges_;
    }

    LevelSetParticleNeighborStorage& LevelSetInteractionStorage::particleNeighbors() noexcept
    {
        return particleNeighbors_;
    }

    const LevelSetParticleNeighborStorage& LevelSetInteractionStorage::particleNeighbors() const noexcept
    {
        return particleNeighbors_;
    }

    void LevelSetInteractionStorage::build(
        const LevelSetParticleStorage& particles,
        const GeometryStorage& geometries)
    {
        constexpr std::size_t k_maxIndexCount = std::numeric_limits<int>::max();
        const std::size_t particleCount = particles.size();
        if (particleCount > k_maxIndexCount)
        {
            throw std::length_error("Level-set particle indices exceed the int index range.");
        }
        if (!particleNeighborRanges_.canGrowTo(particleCount))
        {
            throw std::invalid_argument("Level-set particle count is smaller than the neighbor range row count.");
        }
        std::size_t globalNodeCount = 0;
        for (std::size_t particleIndex = 0; particleIndex < particleCount; ++particleIndex)
        {
            const auto geometryIndex = static_cast<std::size_t>(particles.host(particleIndex).geometryIndex());
            const std::size_t nodeCount = geometries.surfaceNodeCount(geometryIndex);
            if (nodeCount > k_maxIndexCount - globalNodeCount)
            {
                throw std::length_error("Expanded level-set nodes exceed the int index range.");
            }
            globalNodeCount += nodeCount;
        }

        if (!nodeContactRanges_.canGrowTo(globalNodeCount) || !contactHistoryRanges_.canGrowTo(globalNodeCount))
        {
            throw std::invalid_argument("Surface-node count is smaller than the contact or history range row count.");
        }

        std::vector<GlobalSurfaceNode> globalNodes;
        globalNodes.reserve(globalNodeCount);
        for (std::size_t particleIndex = 0; particleIndex < particleCount; ++particleIndex)
        {
            const auto geometryIndex = static_cast<std::size_t>(particles.host(particleIndex).geometryIndex());
            const int firstGeometryNode = geometries.geometry(geometryIndex).surfaceNodeOffset();
            const int nodeCount = static_cast<int>(geometries.surfaceNodeCount(geometryIndex));
            for (int localNodeIndex = 0; localNodeIndex < nodeCount; ++localNodeIndex)
            {
                const int geometryNodeIndex = firstGeometryNode + localNodeIndex;
                globalNodes.emplace_back().setIndices(geometryNodeIndex, static_cast<int>(particleIndex));
            }
        }

        particleNeighborRanges_.reserveHost(particleCount);
        nodeContactRanges_.reserveHost(globalNodeCount);
        contactHistoryRanges_.reserveHost(globalNodeCount);
        particleNeighborRanges_.resizeHost(particleCount);
        nodeContactRanges_.resizeHost(globalNodeCount);
        const std::size_t previousHistoryRangeCount = contactHistoryRanges_.size();
        contactHistoryRanges_.resizeHost(globalNodeCount);
        if (previousHistoryRangeCount > 0 && previousHistoryRangeCount < globalNodeCount)
        {
            const int historyEndOffset = contactHistoryRanges_.host(previousHistoryRangeCount - 1).endOffset();
            for (std::size_t globalNodeIndex = previousHistoryRangeCount; globalNodeIndex < globalNodeCount; ++globalNodeIndex)
            {
                contactHistoryRanges_.host(globalNodeIndex).setEndOffset(historyEndOffset);
            }
        }
        globalSurfaceNodes_.replaceHostRows(std::move(globalNodes));
    }

    void LevelSetInteractionStorage::captureContactHistory()
    {
        const auto activeContactCount = static_cast<std::size_t>(contactCount());
        if (activeContactCount > contacts_.size())
        {
            throw std::out_of_range("Scanned contact count exceeds the available host contacts.");
        }
        contactHistories_.reserveHost(activeContactCount);
        contactHistoryRanges_.reserveHost(nodeContactRanges_.size());
        contactHistories_.resizeHost(activeContactCount);
        contactHistoryRanges_.resizeHost(nodeContactRanges_.size());
        for (std::size_t contactIndex = 0; contactIndex < activeContactCount; ++contactIndex)
        {
            contactHistories_.host(contactIndex).capture(contacts_.host(contactIndex));
        }
        for (std::size_t ownerIndex = 0; ownerIndex < nodeContactRanges_.size(); ++ownerIndex)
        {
            contactHistoryRanges_.host(ownerIndex).setEndOffset(nodeContactRanges_.host(ownerIndex).endOffset());
        }
    }

    int LevelSetInteractionStorage::contactCount() const noexcept
    {
        const std::size_t ownerCount = nodeContactRanges_.size();
        return ownerCount == 0 ? 0 : nodeContactRanges_.host(ownerCount - 1).endOffset();
    }

#if FUNDEMGAMMA_HAS_CUDA
    int LevelSetInteractionStorage::readDeviceRangeCount(
        const NeighborRangeStorage& ranges,
        cudaStream_t stream) const
    {
        const auto endOffsets = ranges.device<NeighborRange::EndOffsetField>();
        if (endOffsets.size == 0)
        {
            return 0;
        }
        int entryCount = 0;
        const int* finalEndOffset = endOffsets.data + (endOffsets.size - 1);
        cudaError_t status = cudaMemcpyAsync(&entryCount, finalEndOffset, sizeof(entryCount),
                                             cudaMemcpyDeviceToHost, stream);
        if (status == cudaSuccess)
        {
            status = cudaStreamSynchronize(stream);
        }
        if (status != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(status));
        }
        if (entryCount < 0)
        {
            throw std::range_error("The scanned range count is outside the supported index range.");
        }
        return entryCount;
    }
#endif
} // namespace fundem
