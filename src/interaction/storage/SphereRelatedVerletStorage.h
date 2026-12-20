/// @file SphereRelatedVerletStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "interaction/storage/NeighborRangeStorage.h"
#include "math/Vec3.h"

#if FUNDEMGAMMA_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstddef>

namespace fundem
{
    /// Stores buffered sphere-related pairs and their reference positions in original sphere order.
    /// Each owner range indexes the packed slave indices captured at its last rebuild.
    class SphereRelatedVerletStorage
    {
    public:
#if FUNDEMGAMMA_HAS_CUDA
        /// Uploads the reset ranges, empty slave list and reference positions on the supplied stream.
        /// @param stream Stream on the owning device. Transfers complete before return.
        void upload(cudaStream_t stream);
#endif

        /// Borrows the ranges indexed by original sphere owner.
        NeighborRangeStorage& neighborRanges() noexcept;
        /// Borrows the read-only ranges indexed by original sphere owner.
        const NeighborRangeStorage& neighborRanges() const noexcept;

        /// Borrows the packed original slave particle indices.
        HostDeviceStorage<int>& slaveParticleIndices() noexcept;
        /// Borrows the read-only packed original slave particle indices.
        const HostDeviceStorage<int>& slaveParticleIndices() const noexcept;

        /// Borrows the master reference positions indexed by original sphere.
        HostDeviceStorage<Vec3>& masterReferencePositions() noexcept;
        /// Borrows the read-only master reference positions indexed by original sphere.
        const HostDeviceStorage<Vec3>& masterReferencePositions() const noexcept;

        /// Borrows the level-set centers saved when building mixed candidates.
        HostDeviceStorage<Vec3>& slaveReferencePositions() noexcept;
        /// Borrows the read-only level-set reference centers. Sphere pairs use the master table for both ends.
        const HostDeviceStorage<Vec3>& slaveReferencePositions() const noexcept;

        /// Invalidates candidates and sets the host range and reference lengths for the model.
        /// @param sphereCount Number of spheres in the model.
        void reset(std::size_t sphereCount, std::size_t levelSetCount = 0);

        /// Returns whether candidates and reference positions describe the same committed rebuild.
        bool hasValidNeighbors() const noexcept;
        /// Marks the candidates and reference positions ready for reuse.
        void markNeighborsValid() noexcept;
        /// Requires another rebuild before using the candidates.
        void invalidateNeighbors() noexcept;

    private:
        NeighborRangeStorage neighborRanges_; ///< Neighbor ranges per original owner.
        HostDeviceStorage<int> slaveParticleIndices_{0, -1}; ///< Packed original slave indices.
        HostDeviceStorage<Vec3> masterReferencePositions_; ///< Sphere centers at rebuild [m].
        HostDeviceStorage<Vec3> slaveReferencePositions_; ///< Level-set centers for mixed pairs only.
        bool hasValidNeighbors_{false}; ///< True when the candidate ranges and references are ready.
    };
} // namespace fundem
