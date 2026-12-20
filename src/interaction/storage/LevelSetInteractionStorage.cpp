/// @file LevelSetInteractionStorage.cpp
#include "LevelSetInteractionStorage.h"

#include "geometry/storage/GeometryStorage.h"

#if FUNDEMGAMMA_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fundem
{
#if FUNDEMGAMMA_HAS_CUDA
    void LevelSetInteractionStorage::upload(cudaStream_t stream)
    {
        const int uploadedContactCount = contactCount();
        if (uploadedContactCount < 0)
        {
            throw std::range_error("The final host contact range end offset is negative.");
        }
        const auto globalSurfaceNodeCount = globalSurfaceNodes_.size();
        if (nodeContactRanges_.size() != globalSurfaceNodeCount ||
            contactHistoryRanges_.size() != globalSurfaceNodeCount)
        {
            throw std::invalid_argument("Level-set contact and history ranges must have one row per surface node.");
        }
        if (!particleNeighborRanges_.canGrowTo(particleNeighborRanges_.size()) ||
            !nodeContactRanges_.canGrowTo(globalSurfaceNodeCount) ||
            !contactHistoryRanges_.canGrowTo(globalSurfaceNodeCount))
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

        invalidateParticleNeighborCache();
        nodeContactRanges_.upload(stream);
        contacts_.upload(stream);
        contactHistoryRanges_.upload(stream);
        contactHistories_.upload(stream);
        bonds_.upload(stream);
        globalSurfaceNodes_.upload(stream);
        particleNeighborRanges_.upload(stream);
        particleNeighbors_.upload(stream);
        contactCountDevice_ = uploadedContactCount;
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
        const int activeNeighborCount = NeighborRange::downloadTotalCount(particleNeighborRanges_, stream);
        particleNeighbors_.ensureRowsDevice(static_cast<std::size_t>(activeNeighborCount), stream);
        return activeNeighborCount;
    }

    int LevelSetInteractionStorage::downloadContactCount(cudaStream_t stream)
    {
        const int activeContactCount = NeighborRange::downloadTotalCount(nodeContactRanges_, stream);
        contacts_.ensureRowsDevice(static_cast<std::size_t>(activeContactCount), stream);
        contactCountDevice_ = activeContactCount;
        return contactCountDevice_;
    }

    void LevelSetInteractionStorage::captureContactHistory(cudaStream_t stream)
    {
        using Current = LevelSetContact;
        contactHistories_.assignRowsFromDevice<
            Current::SlaveParticleIndexField, Current::TangentialSpringDeformationField>(
                contacts_, static_cast<std::size_t>(contactCountDevice_), stream);
        contactHistoryRanges_.assignRowsFromDevice<NeighborRange::EndOffsetField>(
            nodeContactRanges_, nodeContactRanges_.device<NeighborRange::EndOffsetField>().size_, stream);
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

    LevelSetParticleVerletReferencePoseStorage& LevelSetInteractionStorage::particleNeighborReferencePoses() noexcept
    {
        return particleNeighborReferencePoses_;
    }

    const LevelSetParticleVerletReferencePoseStorage&
    LevelSetInteractionStorage::particleNeighborReferencePoses() const noexcept
    {
        return particleNeighborReferencePoses_;
    }

    LevelSetParticleVerletReferencePoseStorage& LevelSetInteractionStorage::surfaceNodeNeighborReferencePoses() noexcept
    {
        return surfaceNodeNeighborReferencePoses_;
    }

    const LevelSetParticleVerletReferencePoseStorage&
    LevelSetInteractionStorage::surfaceNodeNeighborReferencePoses() const noexcept
    {
        return surfaceNodeNeighborReferencePoses_;
    }

    LevelSetParticleSurfaceNodeNeighborStorage& LevelSetInteractionStorage::surfaceNodeNeighbors() noexcept
    {
        return surfaceNodeNeighbors_;
    }

    const LevelSetParticleSurfaceNodeNeighborStorage& LevelSetInteractionStorage::surfaceNodeNeighbors() const noexcept
    {
        return surfaceNodeNeighbors_;
    }

    bool LevelSetInteractionStorage::hasValidParticleNeighborCache() const noexcept
    {
        return particleNeighborCacheValid_;
    }

    bool LevelSetInteractionStorage::hasValidSurfaceNodeNeighborCache() const noexcept
    {
        return surfaceNodeNeighborCacheValid_;
    }

    void LevelSetInteractionStorage::markParticleNeighborCacheValid() noexcept
    {
        particleNeighborCacheValid_ = true;
        invalidateSurfaceNodeNeighborCache();
    }

    void LevelSetInteractionStorage::markSurfaceNodeNeighborCacheValid() noexcept
    {
        surfaceNodeNeighborCacheValid_ = true;
    }

    void LevelSetInteractionStorage::invalidateParticleNeighborCache() noexcept
    {
        particleNeighborCacheValid_ = false;
        invalidateSurfaceNodeNeighborCache();
    }

    void LevelSetInteractionStorage::invalidateSurfaceNodeNeighborCache() noexcept
    {
        surfaceNodeNeighborCacheValid_ = false;
    }

    const std::vector<int>& LevelSetInteractionStorage::globalSurfaceNodeOffsetsByLevelSetParticle() const noexcept
    {
        return globalSurfaceNodeOffsetsByLevelSetParticle_;
    }

    std::vector<std::vector<LevelSetContact>>& LevelSetInteractionStorage::contactSearchBlocksHost() noexcept
    {
        return contactSearchBlocksHost_;
    }

    std::vector<std::vector<LevelSetParticleNeighbor>>&
    LevelSetInteractionStorage::particleNeighborSearchBlocksHost() noexcept
    {
        return particleNeighborSearchBlocksHost_;
    }

    void LevelSetInteractionStorage::build(
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries)
    {
        constexpr std::size_t k_maxIndexCount = std::numeric_limits<int>::max();
        const std::size_t particleCount = levelSetParticles.size();
        if (particleCount > k_maxIndexCount)
        {
            throw std::length_error("Level-set particle indices exceed the int index range.");
        }
        if (!particleNeighborRanges_.canGrowTo(particleCount))
        {
            throw std::invalid_argument("Level-set particle count is smaller than the neighbor range row count.");
        }
        std::vector<int> globalSurfaceNodeOffsetsByLevelSetParticle(particleCount + 1);
        std::size_t globalSurfaceNodeCount = 0;
        for (std::size_t particleIndex = 0; particleIndex < particleCount; ++particleIndex)
        {
            const auto geometryIndex = static_cast<std::size_t>(levelSetParticles.host(particleIndex).geometryIndex());
            const std::size_t particleSurfaceNodeCount = geometries.surfaceNodeCount(geometryIndex);
            if (particleSurfaceNodeCount > k_maxIndexCount - globalSurfaceNodeCount)
            {
                throw std::length_error("Expanded level-set nodes exceed the int index range.");
            }
            globalSurfaceNodeCount += particleSurfaceNodeCount;
            globalSurfaceNodeOffsetsByLevelSetParticle[particleIndex + 1] = static_cast<int>(globalSurfaceNodeCount);
        }

        if (!nodeContactRanges_.canGrowTo(globalSurfaceNodeCount) ||
            !contactHistoryRanges_.canGrowTo(globalSurfaceNodeCount))
        {
            throw std::invalid_argument("Surface-node count is smaller than the contact or history range row count.");
        }

        std::vector<GlobalSurfaceNode> globalSurfaceNodeRows;
        globalSurfaceNodeRows.reserve(globalSurfaceNodeCount);
        for (std::size_t particleIndex = 0; particleIndex < particleCount; ++particleIndex)
        {
            const auto geometryIndex = static_cast<std::size_t>(levelSetParticles.host(particleIndex).geometryIndex());
            const int firstGeometrySurfaceNodeIndex = geometries.geometry(geometryIndex).surfaceNodeOffset();
            const int particleSurfaceNodeCount = globalSurfaceNodeOffsetsByLevelSetParticle[particleIndex + 1] -
                globalSurfaceNodeOffsetsByLevelSetParticle[particleIndex];
            for (int localSurfaceNodeIndex = 0; localSurfaceNodeIndex < particleSurfaceNodeCount;
                 ++localSurfaceNodeIndex)
            {
                const int geometrySurfaceNodeIndex = firstGeometrySurfaceNodeIndex + localSurfaceNodeIndex;
                globalSurfaceNodeRows.emplace_back().setIndices(geometrySurfaceNodeIndex,
                                                                static_cast<int>(particleIndex));
            }
        }

        particleNeighborRanges_.reserveHost(particleCount);
        nodeContactRanges_.reserveHost(globalSurfaceNodeCount);
        contactHistoryRanges_.reserveHost(globalSurfaceNodeCount);
        invalidateParticleNeighborCache();
        particleNeighborRanges_.resizeHost(particleCount);
        const std::size_t previousContactRangeCount = nodeContactRanges_.size();
        nodeContactRanges_.resizeHost(globalSurfaceNodeCount);
        if (previousContactRangeCount > 0 && previousContactRangeCount < globalSurfaceNodeCount)
        {
            const int contactEndOffset = nodeContactRanges_.host(previousContactRangeCount - 1).endOffset();
            for (std::size_t globalSurfaceNodeIndex = previousContactRangeCount;
                 globalSurfaceNodeIndex < globalSurfaceNodeCount;
                 ++globalSurfaceNodeIndex)
            {
                nodeContactRanges_.host(globalSurfaceNodeIndex).setEndOffset(contactEndOffset);
            }
        }
        contactHistoryRanges_.resizeHost(globalSurfaceNodeCount);
        globalSurfaceNodes_.replaceRowsHost(std::move(globalSurfaceNodeRows));
        globalSurfaceNodeOffsetsByLevelSetParticle_.swap(globalSurfaceNodeOffsetsByLevelSetParticle);
    }

    void LevelSetInteractionStorage::captureContactHistory()
    {
        detail::launchCaptureContactHistory(
            contactHistories_, contactHistoryRanges_, contacts_, nodeContactRanges_, contactCount());
    }

    int LevelSetInteractionStorage::contactCount() const noexcept
    {
        const std::size_t ownerCount = nodeContactRanges_.size();
        return ownerCount == 0 ? 0 : nodeContactRanges_.host(ownerCount - 1).endOffset();
    }
} // namespace fundem
