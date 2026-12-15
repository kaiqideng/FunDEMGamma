/// @file LevelSetParticleSurfaceNodeNeighborStorage.cpp
#include "LevelSetParticleSurfaceNodeNeighborStorage.h"

namespace fundem
{
    HostDeviceStorage<LevelSetParticleSurfaceNodeNeighborStorage::Index>&
    LevelSetParticleSurfaceNodeNeighborStorage::activeGlobalSurfaceNodeIndices() noexcept
    {
        return activeGlobalSurfaceNodeIndices_;
    }

    const HostDeviceStorage<LevelSetParticleSurfaceNodeNeighborStorage::Index>&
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

    HostDeviceStorage<LevelSetParticleSurfaceNodeNeighborStorage::Index>&
    LevelSetParticleSurfaceNodeNeighborStorage::particleNeighborRowIndices() noexcept
    {
        return particleNeighborRowIndices_;
    }

    const HostDeviceStorage<LevelSetParticleSurfaceNodeNeighborStorage::Index>&
    LevelSetParticleSurfaceNodeNeighborStorage::particleNeighborRowIndices() const noexcept
    {
        return particleNeighborRowIndices_;
    }
} // namespace fundem
