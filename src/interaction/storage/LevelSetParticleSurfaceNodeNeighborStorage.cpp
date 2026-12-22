/// @file LevelSetParticleSurfaceNodeNeighborStorage.cpp
#include "LevelSetParticleSurfaceNodeNeighborStorage.h"

namespace fundem
{
#if FUNDEMGAMMA_HAS_CUDA
    std::size_t LevelSetParticleSurfaceNodeNeighborStorage::contactScanBlockCount(std::size_t globalNodeCount) noexcept
    {
        return (globalNodeCount + k_nodesPerContactScanBlock - 1) / k_nodesPerContactScanBlock;
    }

    HostDeviceStorage<int>& LevelSetParticleSurfaceNodeNeighborStorage::activeNodeCount() noexcept
    {
        return activeNodeCount_;
    }
#endif

    HostDeviceStorage<int>&
    LevelSetParticleSurfaceNodeNeighborStorage::activeGlobalSurfaceNodeIndices() noexcept
    {
        return activeGlobalSurfaceNodeIndices_;
    }

    const HostDeviceStorage<int>&
    LevelSetParticleSurfaceNodeNeighborStorage::activeGlobalSurfaceNodeIndices() const noexcept
    {
        return activeGlobalSurfaceNodeIndices_;
    }

    NeighborRangeStorage& LevelSetParticleSurfaceNodeNeighborStorage::nodeNeighborRanges() noexcept
    {
        return nodeNeighborRanges_;
    }

    const NeighborRangeStorage& LevelSetParticleSurfaceNodeNeighborStorage::nodeNeighborRanges() const noexcept
    {
        return nodeNeighborRanges_;
    }

    HostDeviceStorage<int>&
    LevelSetParticleSurfaceNodeNeighborStorage::particleNeighborRowIndices() noexcept
    {
        return particleNeighborRowIndices_;
    }

    const HostDeviceStorage<int>&
    LevelSetParticleSurfaceNodeNeighborStorage::particleNeighborRowIndices() const noexcept
    {
        return particleNeighborRowIndices_;
    }
} // namespace fundem
