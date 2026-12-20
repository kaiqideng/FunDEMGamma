/// @file LevelSetInteractionStorage.h
#pragma once

#include "interaction/storage/BondStorage.h"
#include "interaction/storage/ContactHistoryRangeStorage.h"
#include "interaction/storage/GlobalSurfaceNodeStorage.h"
#include "interaction/storage/LevelSetContactHistoryStorage.h"
#include "interaction/storage/LevelSetContactStorage.h"
#include "interaction/storage/LevelSetParticleNeighborStorage.h"
#include "interaction/storage/LevelSetParticleSurfaceNodeNeighborStorage.h"
#include "interaction/storage/NeighborRangeStorage.h"
#include "interaction/types/LevelSetParticleVerletReferencePose.h"
#include "particle/storage/LevelSetParticleStorage.h"

#if FUNDEMGAMMA_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstddef>
#include <vector>

namespace fundem
{
    class GeometryStorage;

    using LevelSetParticleVerletReferencePoseStorage = HostDeviceStorage<LevelSetParticleVerletReferencePose>;

    /// Owns level-set particle candidates, nodal contacts, histories and persistent bonds for a level-set pair batch.
    /// Candidate ranges use particle rows. Contact and history ranges use global surface-node rows.
    class LevelSetInteractionStorage
    {
    public:
        /// Borrows the host rows of a level-set interaction batch for read-only access.
        class ConstHostView
        {
        public:
            /// Borrows a batch that must outlive this view.
            explicit ConstHostView(const LevelSetInteractionStorage& storage) noexcept : storage_(storage)
            {
            }

            /// Returns the active contact count from the host range scan.
            int contactCount() const noexcept
            {
                return storage_.contactCount();
            }

            /// Borrows the current contact ranges by master surface node.
            NeighborRangeStorage::ConstHostView nodeContactRanges() const noexcept
            {
                return storage_.nodeContactRanges_.viewHost();
            }

            /// Borrows the current contact rows.
            LevelSetContactStorage::ConstHostView contacts() const noexcept
            {
                return storage_.contacts_.viewHost();
            }

            /// Borrows the range ends from the preceding contact evaluation.
            ContactHistoryRangeStorage::ConstHostView contactHistoryRanges() const noexcept
            {
                return storage_.contactHistoryRanges_.viewHost();
            }

            /// Borrows the spring states captured from the preceding evaluation.
            LevelSetContactHistoryStorage::ConstHostView contactHistories() const noexcept
            {
                return storage_.contactHistories_.viewHost();
            }

            /// Borrows the persistent bonds assigned to this batch.
            BondStorage::ConstHostView bonds() const noexcept
            {
                return storage_.bonds_.viewHost();
            }

            /// Borrows the mapping from particle surface nodes to shared geometry.
            GlobalSurfaceNodeStorage::ConstHostView globalSurfaceNodes() const noexcept
            {
                return storage_.globalSurfaceNodes_.viewHost();
            }

            /// Borrows the candidate ranges by master level-set particle.
            NeighborRangeStorage::ConstHostView particleNeighborRanges() const noexcept
            {
                return storage_.particleNeighborRanges_.viewHost();
            }

            /// Borrows the candidate neighbor rows and their contact areas.
            LevelSetParticleNeighborStorage::ConstHostView particleNeighbors() const noexcept
            {
                return storage_.particleNeighbors_.viewHost();
            }

        private:
            const LevelSetInteractionStorage& storage_;
        };

        /// Borrows this batch's host rows without exposing its device layout.
        ConstHostView viewHost() const noexcept
        {
            return ConstHostView{*this};
        }

#if FUNDEMGAMMA_HAS_CUDA
        // CUDA stream operations
        /// Borrows the compact contact scan workspace. Global node ranges remain the public result.
        NeighborRangeStorage& activeNodeContactRanges() noexcept
        {
            return activeNodeContactRanges_;
        }

        /// Uploads all interaction tables from their host rows on the supplied stream.
        /// Throws std::invalid_argument if existing host and device range rows differ.
        void upload(cudaStream_t stream);

        /// Downloads every interaction table to its host rows on the supplied stream.
        /// Each table must have an initialized device layout.
        void download(cudaStream_t stream);

        /// Reads the scanned candidate count and ensures device rows in the particle neighbor table.
        int downloadParticleNeighborCount(cudaStream_t stream);

        /// Reads and saves the scanned contact total and grows the device contact rows if needed.
        /// Reacquire the contact view before launching the fill kernel. Host contact rows grow on download.
        int downloadContactCount(cudaStream_t stream);

        /// Enqueues the current contact history on stream. Order readers on the same stream or wait explicitly.
        void captureContactHistory(cudaStream_t stream);
#endif

        // Operations without a stream
        /// Borrows the current contact ranges by master surface node for writable access.
        NeighborRangeStorage& nodeContactRanges() noexcept;
        /// Borrows the current contact ranges by master surface node for read-only access.
        const NeighborRangeStorage& nodeContactRanges() const noexcept;

        /// Borrows the current contact rows for writable access.
        LevelSetContactStorage& contacts() noexcept;
        /// Borrows the current contact rows for read-only access.
        const LevelSetContactStorage& contacts() const noexcept;

        /// Borrows the end offsets for the previously captured contacts for writable access.
        ContactHistoryRangeStorage& contactHistoryRanges() noexcept;
        /// Borrows the end offsets for the previously captured contacts for read-only access.
        const ContactHistoryRangeStorage& contactHistoryRanges() const noexcept;

        /// Borrows the spring states captured from the preceding evaluation for writable access.
        LevelSetContactHistoryStorage& contactHistories() noexcept;
        /// Borrows the spring states captured from the preceding evaluation for read-only access.
        const LevelSetContactHistoryStorage& contactHistories() const noexcept;

        /// Borrows the persistent bonds assigned to this pair type for writable access.
        BondStorage& bonds() noexcept;
        /// Borrows the persistent bonds assigned to this pair type for read-only access.
        const BondStorage& bonds() const noexcept;

        /// Borrows the global node-to-geometry mapping for the current particle layout for writable access.
        GlobalSurfaceNodeStorage& globalSurfaceNodes() noexcept;
        /// Borrows the global node-to-geometry mapping for the current particle layout for read-only access.
        const GlobalSurfaceNodeStorage& globalSurfaceNodes() const noexcept;

        /// Borrows the candidate ranges by master level-set particle for writable access.
        NeighborRangeStorage& particleNeighborRanges() noexcept;
        /// Borrows the candidate ranges by master level-set particle for read-only access.
        const NeighborRangeStorage& particleNeighborRanges() const noexcept;

        /// Borrows the candidate neighbors and the areas recorded by detection for writable access.
        LevelSetParticleNeighborStorage& particleNeighbors() noexcept;
        /// Borrows the candidate neighbors and the areas recorded by detection for read-only access.
        const LevelSetParticleNeighborStorage& particleNeighbors() const noexcept;

        /// Borrows the particle candidate reference poses for writable access.
        LevelSetParticleVerletReferencePoseStorage& particleNeighborReferencePoses() noexcept;
        /// Borrows the particle candidate reference poses for read-only access.
        const LevelSetParticleVerletReferencePoseStorage& particleNeighborReferencePoses() const noexcept;

        /// Borrows the surface-node candidate reference poses for writable access.
        LevelSetParticleVerletReferencePoseStorage& surfaceNodeNeighborReferencePoses() noexcept;
        /// Borrows the surface-node candidate reference poses for read-only access.
        const LevelSetParticleVerletReferencePoseStorage& surfaceNodeNeighborReferencePoses() const noexcept;

        /// Borrows the buffered surface-node candidate table for writable access.
        LevelSetParticleSurfaceNodeNeighborStorage& surfaceNodeNeighbors() noexcept;
        /// Borrows the buffered surface-node candidate table for read-only access.
        const LevelSetParticleSurfaceNodeNeighborStorage& surfaceNodeNeighbors() const noexcept;

        /// Returns whether the particle candidate table and its reference poses have been built.
        bool hasValidParticleNeighborCache() const noexcept;
        /// Returns whether the surface-node table matches the current particle candidate table.
        bool hasValidSurfaceNodeNeighborCache() const noexcept;
        /// Publishes a completed particle candidate rebuild and invalidates dependent surface-node rows.
        void markParticleNeighborCacheValid() noexcept;
        /// Publishes a completed surface-node rebuild against a valid particle candidate table.
        void markSurfaceNodeNeighborCacheValid() noexcept;
        /// Invalidates both candidate tables while retaining their allocated storage.
        void invalidateParticleNeighborCache() noexcept;
        /// Invalidates the surface-node candidate table while retaining its allocated storage.
        void invalidateSurfaceNodeNeighborCache() noexcept;

        /// Borrows global surface-node offsets in LevelSet particle order, including the terminal end offset.
        const std::vector<int>& globalSurfaceNodeOffsetsByLevelSetParticle() const noexcept;
        /// Returns the alternate host ranges used until the next contact search succeeds.
        std::vector<NeighborRange>& contactRangeScratchHost() noexcept
        {
            return contactRangeScratchHost_;
        }

        /// Borrows reusable CPU nodal contact buffers in search block order.
        std::vector<std::vector<LevelSetContact>>& contactSearchBlocksHost() noexcept;
        /// Borrows reusable CPU candidate buffers in search block order.
        std::vector<std::vector<LevelSetParticleNeighbor>>& particleNeighborSearchBlocksHost() noexcept;

        /// Grows host ranges for the current particles and refreshes the global surface-node mapping.
        /// Preserves existing range rows. Handle deleted owners before calling build.
        void build(const LevelSetParticleStorage& levelSetParticles, const GeometryStorage& geometries);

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
        NeighborRangeStorage activeNodeContactRanges_; ///< Scan workspace, indexed by active node row.
        int contactCountDevice_{0}; ///< Active contact count of the current device ranges.
#endif

        NeighborRangeStorage nodeContactRanges_; ///< Current contact ranges indexed by global surface node.
        LevelSetContactStorage contacts_; ///< Current contacts grouped by master surface node.
        ContactHistoryRangeStorage contactHistoryRanges_; ///< Previous range ends by global surface node.
        LevelSetContactHistoryStorage contactHistories_; ///< Previous tangential springs by master surface node.
        BondStorage bonds_; ///< Bonds retained across contact rebuilds in this batch.
        GlobalSurfaceNodeStorage globalSurfaceNodes_; ///< Expanded particle nodes mapped to shared geometry.
        NeighborRangeStorage particleNeighborRanges_; ///< Candidate ranges indexed by master level-set particle.
        LevelSetParticleNeighborStorage particleNeighbors_; ///< Candidate slaves and their active contact areas.
        LevelSetParticleVerletReferencePoseStorage particleNeighborReferencePoses_; ///< Poses at particle-table build.
        LevelSetParticleVerletReferencePoseStorage surfaceNodeNeighborReferencePoses_; ///< Poses at node-table build.
        LevelSetParticleSurfaceNodeNeighborStorage surfaceNodeNeighbors_; ///< Buffered node-to-particle-pair rows.
        bool particleNeighborCacheValid_{false}; ///< References match the buffered particle table.
        bool surfaceNodeNeighborCacheValid_{false}; ///< References and rows match the buffered surface-node table.
        std::vector<int> globalSurfaceNodeOffsetsByLevelSetParticle_; ///< Includes the terminal end offset.
        std::vector<NeighborRange> contactRangeScratchHost_; ///< Alternate ranges for host contact detection.
        std::vector<std::vector<LevelSetContact>> contactSearchBlocksHost_; ///< CPU scratch contacts by search block.
        std::vector<std::vector<LevelSetParticleNeighbor>> particleNeighborSearchBlocksHost_; ///< CPU candidate blocks.
    };
} // namespace fundem
