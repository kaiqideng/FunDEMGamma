/// @file SphereSphereVerletStorage.cpp
#include "SphereSphereVerletStorage.h"

namespace fundem
{
#if FUNDEMGAMMA_HAS_CUDA
    void SphereSphereVerletStorage::upload(cudaStream_t stream)
    {
        neighborRanges_.upload(stream);
        slaveSphereIndices_.upload(stream);
        referencePositions_.upload(stream);
    }
#endif

    NeighborRangeStorage& SphereSphereVerletStorage::neighborRanges() noexcept
    {
        return neighborRanges_;
    }

    const NeighborRangeStorage& SphereSphereVerletStorage::neighborRanges() const noexcept
    {
        return neighborRanges_;
    }

    HostDeviceStorage<SphereSphereVerletStorage::SlaveSphereIndex>&
    SphereSphereVerletStorage::slaveSphereIndices() noexcept
    {
        return slaveSphereIndices_;
    }

    const HostDeviceStorage<SphereSphereVerletStorage::SlaveSphereIndex>&
    SphereSphereVerletStorage::slaveSphereIndices() const noexcept
    {
        return slaveSphereIndices_;
    }

    HostDeviceStorage<SphereSphereVerletStorage::ReferencePosition>&
    SphereSphereVerletStorage::referencePositions() noexcept
    {
        return referencePositions_;
    }

    const HostDeviceStorage<SphereSphereVerletStorage::ReferencePosition>&
    SphereSphereVerletStorage::referencePositions() const noexcept
    {
        return referencePositions_;
    }

    void SphereSphereVerletStorage::reset(std::size_t sphereCount)
    {
        invalidateNeighbors();
        neighborRanges_.resizeHost(sphereCount);
        referencePositions_.resizeHost(sphereCount);
        slaveSphereIndices_.resizeHost(0);
    }

    bool SphereSphereVerletStorage::hasValidNeighbors() const noexcept
    {
        return hasValidNeighbors_;
    }

    void SphereSphereVerletStorage::markNeighborsValid() noexcept
    {
        hasValidNeighbors_ = true;
    }

    void SphereSphereVerletStorage::invalidateNeighbors() noexcept
    {
        hasValidNeighbors_ = false;
    }
} // namespace fundem
