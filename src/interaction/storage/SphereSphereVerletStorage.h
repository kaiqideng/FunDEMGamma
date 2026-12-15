/// @file SphereSphereVerletStorage.h
#pragma once

#include "data/DeviceLayout.h"
#include "data/HostDeviceStorage.h"
#include "interaction/storage/NeighborRangeStorage.h"
#include "math/Vec3.h"

#if FUNDEMGAMMA_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstddef>

namespace fundem
{
    /// Owns buffered sphere pairs and their reference positions in original sphere index order.
    /// Each owner range indexes the packed slave indices captured at its last rebuild.
    class SphereSphereVerletStorage
    {
    public:
        /// Stores one original slave sphere index in an owner range.
        class SlaveSphereIndex
        {
        public:
            int value{-1}; ///< Original slave sphere index.

            inline static constexpr auto k_valueMember = &SlaveSphereIndex::value;
            using ValueField = MemberField<&k_valueMember>;
            using Layout = DeviceLayout<ValueField>;
        };

        /// Stores the position of one sphere when the current neighbor cache was built.
        class ReferencePosition
        {
        public:
            Vec3 value{}; ///< Reference world-space center [m].

            inline static constexpr auto k_valueMember = &ReferencePosition::value;
            using ValueField = MemberField<&k_valueMember>;
            using Layout = DeviceLayout<ValueField>;
        };

#if FUNDEMGAMMA_HAS_CUDA
        /// Uploads the reset ranges, empty slave list and reference positions on the supplied stream.
        /// @param stream Stream on the owning device. Transfers complete before return.
        void upload(cudaStream_t stream);
#endif

        /// Borrows the ranges indexed by original sphere owner.
        NeighborRangeStorage& neighborRanges() noexcept;
        /// Borrows the read-only ranges indexed by original sphere owner.
        const NeighborRangeStorage& neighborRanges() const noexcept;

        /// Borrows the packed original slave sphere indices.
        HostDeviceStorage<SlaveSphereIndex>& slaveSphereIndices() noexcept;
        /// Borrows the read-only packed original slave sphere indices.
        const HostDeviceStorage<SlaveSphereIndex>& slaveSphereIndices() const noexcept;

        /// Borrows the reference positions indexed by original sphere.
        HostDeviceStorage<ReferencePosition>& referencePositions() noexcept;
        /// Borrows the read-only reference positions indexed by original sphere.
        const HostDeviceStorage<ReferencePosition>& referencePositions() const noexcept;

        /// Invalidates candidates and sets the host range and reference lengths for the model.
        /// @param sphereCount Number of spheres in the model.
        void reset(std::size_t sphereCount);

        /// Returns whether candidates and reference positions describe the same committed rebuild.
        bool hasValidNeighbors() const noexcept;
        /// Marks the candidates and reference positions ready for reuse.
        void markNeighborsValid() noexcept;
        /// Requires another rebuild before using the candidates.
        void invalidateNeighbors() noexcept;

    private:
        NeighborRangeStorage neighborRanges_; ///< Neighbor ranges per original owner.
        HostDeviceStorage<SlaveSphereIndex> slaveSphereIndices_; ///< Packed original slave indices.
        HostDeviceStorage<ReferencePosition> referencePositions_; ///< World centers at rebuild [m].
        bool hasValidNeighbors_{false}; ///< True when the candidate ranges and references are ready.
    };
} // namespace fundem
