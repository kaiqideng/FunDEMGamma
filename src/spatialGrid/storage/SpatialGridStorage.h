/// @file SpatialGridStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "math/Constants.h"
#include "math/FixedArray.h"
#include "math/Vec3.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"
#include "spatialGrid/storage/GridCellStorage.h"
#include "spatialGrid/storage/SortedGridParticleStorage.h"
#if FUNDEMGAMMA_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstddef>
#include <cstdint>

namespace fundem
{
    class GeometryStorage;

    /// Owns the grid levels and search tables for one particle population on the host or its owning GPU.
    class SpatialGridStorage
    {
    public:
        static constexpr int k_maximumGridLevelCount = 4;
        static constexpr int k_maximumGridCellCountPerAxis = 65'536;

        /// Geometry and packed table ranges for one grid level, in global row indices.
        class GridLevel
        {
        public:
            Real maximumParticleDiameter_{0};      ///< Largest particle diameter, zero for an empty level [m].
            Real maximumSearchRadius_{0};          ///< Largest conservative search radius for this level [m].
            Vec3 inverseCellSize_{};               ///< Reciprocal cell widths along the world axes [1/m].
            int cellCountsPerAxis_[3]{1, 1, 1};    ///< Cell counts along the three world axes.
            int sortedParticleRowBegin_{0};        ///< First sorted particle row for this grid level.
            int sortedParticleRowEnd_{0};          ///< One past the last sorted particle row.
            int cellRowBegin_{0};                  ///< First cell row reserved for this grid level.
            int cellRowEnd_{0};                    ///< One past the last active host cell row.
            std::uint8_t cellHashBitCount_{1};     ///< Number of low bits needed for the largest spatial cell hash.
            bool isFixedParticleGridLevel_{false}; ///< True for the separate adaptive grid level for fixed particles.
        };

#if FUNDEMGAMMA_HAS_CUDA
        /// Borrows both device tables for reading and snapshots the current grid geometry.
        class SpatialGridView
        {
        public:
            GridCellStorage::ConstDeviceView cells_;
            SortedGridParticleStorage::ConstDeviceView sortedParticles_;
            const int* occupiedSpatialCellCounts_; ///< Live device prefix lengths, indexed by spatial grid level.
            Vec3 minimumBoundary_;
            GridLevel gridLevels_[k_maximumGridLevelCount];
            int gridLevelCount_;
        };

        // CUDA stream operations
        /// Uploads the host mapping and reserves scratch space for allocation-free GPU mapping updates.
        /// Call after building a layout or updating the mapping on the CPU before the next GPU use.
        void upload(cudaStream_t stream);
#endif

        // Host operations
        /// Borrows the cell table containing the current mapping.
        const GridCellStorage& cells() const noexcept;
        /// Borrows the sorted particle-to-cell rows.
        const SortedGridParticleStorage& sortedParticles() const noexcept;
        /// Returns the lower corner shared by every grid level [m].
        const Vec3& minimumBoundary() const noexcept;
        /// Returns the effective upper corner after expanding any collapsed axes [m].
        const Vec3& maximumBoundary() const noexcept;
        /// Borrows metadata for one level. Throws std::out_of_range if the level index is missing.
        const GridLevel& gridLevel(int spatialGridLevelIndex) const;

        /// Initializes grid levels and reserves mapping rows from host sphere radii and domain bounds.
        void build(const SphereStorage& spheres, const Vec3& minimumBoundary, const Vec3& maximumBoundary);

        /// Initializes grid levels and reserves mapping rows using each particle's geometry bounding radius.
        void build(
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const Vec3& minimumBoundary,
            const Vec3& maximumBoundary);

        /// Returns the number of grid levels in the current configuration.
        int gridLevelCount() const noexcept;
        /// Returns the configured particle count across all grid levels.
        std::size_t particleCount() const noexcept;
        /// Returns the configured particle count for the requested grid level.
        int particleCount(int spatialGridLevelIndex) const;
        /// Returns the total number of active host cell rows across all grid levels.
        int cellCount() const noexcept;
        /// Returns the number of active host cell rows in the requested grid level.
        int cellCount(int spatialGridLevelIndex) const;

        /// Returns the active host cell end after CPU mapping. Throws std::out_of_range for an invalid level.
        int cellRowEndHost(int spatialGridLevelIndex) const;

#if FUNDEMGAMMA_HAS_CUDA
        /// Borrows the uploaded tables and live occupancy counts. The view survives device mapping updates.
        /// Use occupiedSpatialCellCounts_ on the GPU. GridLevel::cellRowEnd_ describes only the host mapping.
        SpatialGridView readOnlyDevice() const;
#endif

    private:
        friend void launchUpdateParticleSpatialGridCellMapping(
            SpatialGridStorage&, const SphereStorage&, const Vec3&, const FixedArray<bool, 3>&);
        friend void launchUpdateParticleSpatialGridCellMapping(
            SpatialGridStorage&, const LevelSetParticleStorage&, const Vec3&, const FixedArray<bool, 3>&);
        friend void launchUpdateLevelSetParticleSpatialGridCellMappingHost(
            SpatialGridStorage&, const LevelSetParticleStorage&, const Vec3&, const FixedArray<bool, 3>&);
#if FUNDEMGAMMA_HAS_CUDA
        friend void launchUpdateParticleSpatialGridCellMapping(
            SpatialGridStorage&, const Vec3&, const FixedArray<bool, 3>&, const Vec3*, cudaStream_t);

        /// Sorts one nonempty spatial grid level and selects its occupied cells on stream.
        /// An empty mapping workspace queries the required bytes without executing either operation.
        /// @return Maximum scratch bytes needed by the two sequential CUB operations.
        std::size_t launchSortAndSelectSpatialCells(
            int spatialGridLevelIndex,
            HostDeviceStorage<std::byte>::DeviceView spatialGridCellMappingWorkspace,
            cudaStream_t stream);
#endif

        /// Configures adaptive levels and packs the original particle indices within each level.
        /// @tparam t_particleStorage Host particle storage exposing the size, rows and inverse masses of the population.
        /// @tparam t_readParticleRadii Callable that returns the physical and conservative search radii of a host row.
        template <class t_particleStorage, class t_readParticleRadii>
        void buildAdaptiveSpatialGridLevels(
            const t_particleStorage& particles,
            const Vec3& minimumBoundary,
            const Vec3& maximumBoundary,
            t_readParticleRadii readParticleRadii);

        Vec3 minimumBoundary_{};                         ///< Shared lower corner of all grid levels [m].
        Vec3 maximumBoundary_{};                         ///< Shared upper corner after expanding collapsed axes [m].
        GridLevel gridLevels_[k_maximumGridLevelCount]{}; ///< Active grid levels occupy the prefix ending at gridLevelCount_.
        int gridLevelCount_{1};                          ///< One empty grid level before configuration.
        GridCellStorage cells_;                          ///< Packed cell rows across all grid levels.
        SortedGridParticleStorage sortedParticles_;      ///< Particle rows grouped by grid level for hash sorting.
#if FUNDEMGAMMA_HAS_CUDA
        /// Original particle indices for GPU sorting, ascending within each spatial grid level.
        HostDeviceStorage<int> particleIndicesInSpatialGridLevelOrder_{0, -1};
        HostDeviceStorage<int> occupiedSpatialCellCounts_; ///< Number of distinct hashes in each device grid level.
        HostDeviceStorage<std::int64_t> unsortedSpatialCellHashes_; ///< Hash buffer shared by all levels on one stream.
        HostDeviceStorage<std::byte> spatialGridCellMappingWorkspace_; ///< Reusable CUB sort and selection scratch space.
#endif
    };
} // namespace fundem
