/// @file LevelSetParticleSurfaceNodeNeighborStorage.h
#pragma once

#include "data/DeviceLayout.h"
#include "data/HostDeviceStorage.h"
#include "interaction/storage/NeighborRangeStorage.h"

namespace fundem
{
    /// Owns sparse ranges of buffered surface-node candidates, in global master node order.
    /// Candidate rows refer to the current buffered particle table and must be rebuilt when it changes.
    class LevelSetParticleSurfaceNodeNeighborStorage
    {
    public:
        /// Stores one global node index or one row index into the buffered particle candidates.
        class Index
        {
        public:
            int value{-1}; ///< Original global node index or buffered particle candidate row index.

            inline static constexpr auto k_valueMember = &Index::value;
            using ValueField = MemberField<&k_valueMember>;
            using Layout = DeviceLayout<ValueField>;
        };

        /// Borrows the compact owner-to-global-node mapping for writable access.
        HostDeviceStorage<Index>& activeGlobalSurfaceNodeIndices() noexcept;
        /// Borrows the compact owner-to-global-node mapping for read-only access.
        const HostDeviceStorage<Index>& activeGlobalSurfaceNodeIndices() const noexcept;

        /// Borrows the candidate ranges in compact owner order for writable access.
        NeighborRangeStorage& nodeNeighborRanges() noexcept;
        /// Borrows the candidate ranges in compact owner order for read-only access.
        const NeighborRangeStorage& nodeNeighborRanges() const noexcept;

        /// Borrows the buffered particle candidate row references for writable access.
        HostDeviceStorage<Index>& particleNeighborRowIndices() noexcept;
        /// Borrows the buffered particle candidate row references for read-only access.
        const HostDeviceStorage<Index>& particleNeighborRowIndices() const noexcept;

    private:
        HostDeviceStorage<Index> activeGlobalSurfaceNodeIndices_; ///< Global node per retained owner row.
        NeighborRangeStorage nodeNeighborRanges_; ///< Ranges aligned with the retained owners.
        HostDeviceStorage<Index> particleNeighborRowIndices_; ///< References into the buffered particle table.
    };
} // namespace fundem
