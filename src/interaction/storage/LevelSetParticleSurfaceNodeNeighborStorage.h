/// @file LevelSetParticleSurfaceNodeNeighborStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "interaction/storage/NeighborRangeStorage.h"

namespace fundem
{
    /// Owns sparse ranges of buffered surface-node candidates, in global master node order.
    /// Candidate rows refer to the current buffered particle table and must be rebuilt when it changes.
    class LevelSetParticleSurfaceNodeNeighborStorage
    {
    public:
        /// Borrows the compact owner-to-global-node mapping for writable access.
        HostDeviceStorage<int>& activeGlobalSurfaceNodeIndices() noexcept;
        /// Borrows the compact owner-to-global-node mapping for read-only access.
        const HostDeviceStorage<int>& activeGlobalSurfaceNodeIndices() const noexcept;

        /// Borrows the candidate ranges in compact owner order for writable access.
        NeighborRangeStorage& nodeNeighborRanges() noexcept;
        /// Borrows the candidate ranges in compact owner order for read-only access.
        const NeighborRangeStorage& nodeNeighborRanges() const noexcept;

        /// Borrows the buffered particle candidate row references for writable access.
        HostDeviceStorage<int>& particleNeighborRowIndices() noexcept;
        /// Borrows the buffered particle candidate row references for read-only access.
        const HostDeviceStorage<int>& particleNeighborRowIndices() const noexcept;

    private:
        HostDeviceStorage<int> activeGlobalSurfaceNodeIndices_{0, -1}; ///< Global node per retained owner row.
        NeighborRangeStorage nodeNeighborRanges_; ///< Ranges aligned with the retained owners.
        HostDeviceStorage<int> particleNeighborRowIndices_{0, -1}; ///< References into the buffered particle table.
    };
} // namespace fundem
