/// @file SphereRelatedVerletStorage.cpp
#include "SphereRelatedVerletStorage.h"

namespace fundem
{
#if FUNDEMGAMMA_HAS_CUDA
    void SphereRelatedVerletStorage::upload(cudaStream_t stream)
    {
        neighborRanges_.upload(stream);
        slaveParticleIndices_.upload(stream);
        masterReferencePositions_.upload(stream);
        slaveReferencePositions_.upload(stream);
    }
#endif

    NeighborRangeStorage& SphereRelatedVerletStorage::neighborRanges() noexcept
    {
        return neighborRanges_;
    }

    const NeighborRangeStorage& SphereRelatedVerletStorage::neighborRanges() const noexcept
    {
        return neighborRanges_;
    }

    HostDeviceStorage<int>& SphereRelatedVerletStorage::slaveParticleIndices() noexcept
    {
        return slaveParticleIndices_;
    }

    const HostDeviceStorage<int>& SphereRelatedVerletStorage::slaveParticleIndices() const noexcept
    {
        return slaveParticleIndices_;
    }

    HostDeviceStorage<Vec3>& SphereRelatedVerletStorage::masterReferencePositions() noexcept
    {
        return masterReferencePositions_;
    }

    const HostDeviceStorage<Vec3>& SphereRelatedVerletStorage::masterReferencePositions() const noexcept
    {
        return masterReferencePositions_;
    }

    HostDeviceStorage<Vec3>& SphereRelatedVerletStorage::slaveReferencePositions() noexcept
    {
        return slaveReferencePositions_;
    }

    const HostDeviceStorage<Vec3>& SphereRelatedVerletStorage::slaveReferencePositions() const noexcept
    {
        return slaveReferencePositions_;
    }

    void SphereRelatedVerletStorage::reset(std::size_t sphereCount, std::size_t levelSetCount)
    {
        invalidateNeighbors();
        neighborRanges_.resizeHost(sphereCount);
        masterReferencePositions_.resizeHost(sphereCount);
        slaveReferencePositions_.resizeHost(levelSetCount);
        slaveParticleIndices_.resizeHost(0);
    }

    bool SphereRelatedVerletStorage::hasValidNeighbors() const noexcept
    {
        return hasValidNeighbors_;
    }

    void SphereRelatedVerletStorage::markNeighborsValid() noexcept
    {
        hasValidNeighbors_ = true;
    }

    void SphereRelatedVerletStorage::invalidateNeighbors() noexcept
    {
        hasValidNeighbors_ = false;
    }
} // namespace fundem
