/// @file SphereRelatedInteractionStorage.h
#pragma once

#include "interaction/storage/BondStorage.h"
#include "interaction/storage/ContactHistoryRangeStorage.h"
#include "interaction/storage/NeighborRangeStorage.h"
#include "interaction/storage/SphereRelatedContactHistoryStorage.h"
#include "interaction/storage/SphereRelatedContactStorage.h"
#include "particle/storage/SphereStorage.h"

#if FUNDEMGAMMA_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstddef>
#include <vector>

namespace fundem
{
    /// Owns the contacts, search ranges, histories and bonds of one sphere-related particle-pair batch.
    /// Use distinct instances for sphere–sphere and sphere–level-set pairs. A sphere is master in both.
    class SphereRelatedInteractionStorage
    {
    public:
#if FUNDEMGAMMA_HAS_CUDA
        // CUDA stream operations
        /// Uploads all interaction tables from their host rows on the supplied stream.
        /// Throws std::invalid_argument if existing host and device range rows differ.
        void upload(cudaStream_t stream);

        /// Downloads every interaction table to its host rows on the supplied stream.
        /// Each table must have an initialized device layout.
        void download(cudaStream_t stream);

        /// Reads and saves the scanned contact total and grows the device contact rows if needed.
        /// Reacquire the contact view before launching the fill kernel. Host contact rows grow on download.
        int downloadContactCount(cudaStream_t stream);

        /// Enqueues the current contact history on stream. Order readers on the same stream or wait explicitly.
        void captureContactHistory(cudaStream_t stream);
#endif

        // Operations without a stream
        /// Borrows the current contact ranges by master sphere for writable access.
        NeighborRangeStorage& contactRanges() noexcept;
        /// Borrows the current contact ranges by master sphere for read-only access.
        const NeighborRangeStorage& contactRanges() const noexcept;

        /// Borrows the current contact rows for writable access.
        SphereRelatedContactStorage& contacts() noexcept;
        /// Borrows the current contact rows for read-only access.
        const SphereRelatedContactStorage& contacts() const noexcept;

        /// Borrows the end offsets for the previously captured contacts for writable access.
        ContactHistoryRangeStorage& contactHistoryRanges() noexcept;
        /// Borrows the end offsets for the previously captured contacts for read-only access.
        const ContactHistoryRangeStorage& contactHistoryRanges() const noexcept;

        /// Borrows the spring states captured from the preceding evaluation for writable access.
        SphereRelatedContactHistoryStorage& contactHistories() noexcept;
        /// Borrows the spring states captured from the preceding evaluation for read-only access.
        const SphereRelatedContactHistoryStorage& contactHistories() const noexcept;

        /// Borrows the persistent bonds assigned to this pair type for writable access.
        BondStorage& bonds() noexcept;
        /// Borrows the persistent bonds assigned to this pair type for read-only access.
        const BondStorage& bonds() const noexcept;

        /// Returns the alternate host ranges used until the next contact search succeeds.
        std::vector<NeighborRange>& contactRangeScratchHost() noexcept
        {
            return contactRangeScratchHost_;
        }

        /// Borrows reusable CPU contact buffers in search block order.
        std::vector<std::vector<SphereRelatedContact>>& contactSearchBlocksHost() noexcept;

        /// Grows host ranges for the current particles.
        /// Preserves existing range rows. Handle deleted owners before calling build.
        void build(const SphereStorage& spheres);

        /// Captures active host contacts and their owner range ends after the force update.
        void captureContactHistory();

        /// Returns the last host contact end offset, or zero for an empty range table.
        int contactCount() const noexcept;

#if FUNDEMGAMMA_HAS_CUDA
        /// Returns the scanned total from this batch's current range view inside a kernel.
        static __device__ int contactCount(const NeighborRangeStorage::ConstDeviceView& ranges) noexcept
        {
            return ranges.size_ == 0 ? 0 : ranges.get<NeighborRange::EndOffsetField>(ranges.size_ - 1);
        }
#endif

    private:
#if FUNDEMGAMMA_HAS_CUDA
        int contactCountDevice_{0}; ///< Active contact count of the current device ranges.
#endif

        NeighborRangeStorage contactRanges_; ///< Current contact ranges indexed by master sphere.
        SphereRelatedContactStorage contacts_; ///< Current contacts grouped by master sphere.
        ContactHistoryRangeStorage contactHistoryRanges_; ///< Previous contact range ends indexed by master sphere.
        SphereRelatedContactHistoryStorage contactHistories_; ///< Previous spring histories grouped by master sphere.
        BondStorage bonds_; ///< Bonds retained across contact rebuilds in this batch.
        std::vector<NeighborRange> contactRangeScratchHost_; ///< Alternate ranges for host contact detection.
        std::vector<std::vector<SphereRelatedContact>> contactSearchBlocksHost_; ///< CPU scratch rows by search block.
    };
} // namespace fundem
