/// @file SpatialGridStorage.h
#pragma once

#include "data/DeviceLayout.h"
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
            Real maximumParticleDiameter{0};      ///< Largest actual particle diameter in this grid level [m], zero if empty.
            Real maximumSearchRadius{0};          ///< Largest conservative radius used to find candidates on this grid level [m].
            Vec3 inverseCellSize{};               ///< Reciprocal cell widths along the world axes [1/m].
            int cellCountsPerAxis[3]{1, 1, 1};    ///< Number of cells along each axis, one when the domain width is at most the level diameter.
            int sortedParticleRowBegin{0};        ///< First sorted particle row for this grid level.
            int sortedParticleRowEnd{0};          ///< One past the last sorted particle row.
            int cellRowBegin{0};                  ///< First cell row reserved for this grid level.
            int cellRowEnd{0};                    ///< One past the last active cell row.
            bool isFixedParticleGridLevel{false}; ///< True for the separate adaptive grid level for fixed particles.
        };

#if FUNDEMGAMMA_HAS_CUDA
        /// Borrows both device tables for reading and snapshots the current grid geometry.
        class SpatialGridView
        {
        public:
            GridCellStorage::ConstDeviceView cells;
            SortedGridParticleStorage::ConstDeviceView sortedParticles;
            Vec3 minimumBoundary;
            GridLevel gridLevels[k_maximumGridLevelCount];
            int gridLevelCount;
        };

        // CUDA stream operations
        /// Replaces the device mapping and its occupied ranges with the current host mapping.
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
        const GridLevel& gridLevel(int gridLevelIndex) const;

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
        int particleCount(int gridLevelIndex) const;
        /// Returns the total number of active cell rows across all grid levels.
        int cellCount() const noexcept;
        /// Returns the number of active cell rows in the requested grid level.
        int cellCount(int gridLevelIndex) const;

        /// Returns the active host cell end after CPU mapping. Throws std::out_of_range for an invalid level.
        int hostCellRowEnd(int gridLevelIndex) const;

#if FUNDEMGAMMA_HAS_CUDA
        /// Borrows the uploaded tables for reading. Reacquire the view after grid level metadata changes.
        SpatialGridView readOnlyDevice() const;
#endif

    private:
#if FUNDEMGAMMA_HAS_CUDA
        friend void launchUpdateParticleGridCellMapping(SpatialGridStorage&, const SphereStorage&, cudaStream_t);
        friend void launchUpdateParticleGridCellMapping(SpatialGridStorage&, const LevelSetParticleStorage&, cudaStream_t);
#endif
        friend void launchUpdateParticleGridCellMapping(SpatialGridStorage&, const SphereStorage&);
        friend void launchUpdateParticleGridCellMapping(SpatialGridStorage&, const LevelSetParticleStorage&);
        friend void launchUpdateParticleGridCellMapping(
            SpatialGridStorage&, const SphereStorage&, const Vec3&, const FixedArray<bool, 3>&);
        friend void launchUpdateParticleGridCellMapping(
            SpatialGridStorage&, const LevelSetParticleStorage&, const Vec3&, const FixedArray<bool, 3>&);
#if FUNDEMGAMMA_HAS_CUDA
        friend void launchUpdateParticleGridCellMapping(
            SpatialGridStorage&, const SphereStorage&, const Vec3&, const FixedArray<bool, 3>&, cudaStream_t);
        friend void launchUpdateParticleGridCellMapping(
            SpatialGridStorage&, const LevelSetParticleStorage&, const Vec3&, const FixedArray<bool, 3>&, cudaStream_t);
#endif

        /// Configures adaptive levels and packs the original particle indices within each level.
        /// @tparam t_particleStorage Host particle storage exposing the size, rows and inverse masses of the population.
        /// @tparam t_readParticleRadii Callable that returns the physical and conservative search radii of a host row.
        template <class t_particleStorage, class t_readParticleRadii>
        void buildAdaptiveGridLevels(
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
        HostDeviceStorage<SortedGridParticle, DeviceLayout<SortedGridParticle::ParticleIndexField>>
            particleIndicesByGridLevel_; ///< Original particle indices in ascending order within each built grid level.
    };
} // namespace fundem
