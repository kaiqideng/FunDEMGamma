/// @file SpatialGridStorage.cpp
#include "SpatialGridStorage.h"

#include "geometry/storage/GeometryStorage.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fundem
{
    namespace
    {
        constexpr int k_maximumIndex = std::numeric_limits<int>::max();

        /// Converts a host particle count to the int row indexing used by grid tables.
        int convertParticleCountToInt(std::size_t particleCount)
        {
            if (particleCount > static_cast<std::size_t>(k_maximumIndex))
            {
                throw std::length_error("Spatial-grid particle count exceeds the supported index range.");
            }
            return static_cast<int>(particleCount);
        }

        /// Converts a particle bounding radius to a grid diameter [m].
        Real getParticleDiameter(Real radius)
        {
            if (!isFinite(radius) || radius < 0)
            {
                throw std::invalid_argument("Spatial-grid particle radius must be finite and nonnegative.");
            }
            return 2 * radius;
        }

        /// Expands zero-width axes so particle coordinates can be mapped to a nonempty grid.
        Vec3 expandCollapsedGridAxes(const Vec3& minimumBoundary, Vec3 maximumBoundary, Real maximumDiameter)
        {
            if (!isFinite(minimumBoundary) || !isFinite(maximumBoundary))
            {
                throw std::invalid_argument("Spatial-grid boundaries must be finite.");
            }
            for (int axis = 0; axis < 3; ++axis)
            {
                if (maximumBoundary[axis] < minimumBoundary[axis])
                {
                    throw std::invalid_argument("Spatial-grid upper boundary is below the lower boundary.");
                }
                if (maximumBoundary[axis] == minimumBoundary[axis])
                {
                    // A collapsed axis with no positive particle diameter still needs a positive extent.
                    maximumBoundary[axis] = minimumBoundary[axis] + (maximumDiameter > 0 ? maximumDiameter : 1);
                    if (maximumBoundary[axis] == minimumBoundary[axis])
                    {
                        maximumBoundary[axis] = std::nextafter(minimumBoundary[axis], std::numeric_limits<Real>::infinity());
                    }
                }
                const Real extent = maximumBoundary[axis] - minimumBoundary[axis];
                if (!isFinite(extent) || extent <= 0)
                {
                    throw std::invalid_argument("Spatial-grid extents must be finite and positive.");
                }
            }
            return maximumBoundary;
        }

        /// Configures cell counts and inverse cell widths along each axis.
        void configureGridLevelCells(
            SpatialGridStorage::GridLevel& gridLevel,
            const Vec3& domainExtent,
            const Vec3& gridExtent)
        {
            for (int axis = 0; axis < 3; ++axis)
            {
                int axisCellCount = 1;
                // A domain axis shorter than a cell, including a collapsed axis, occupies one cell on every level.
                if (gridLevel.maximumParticleDiameter > 0 && domainExtent[axis] > gridLevel.maximumParticleDiameter)
                {
                    const Real extentToDiameterRatio = domainExtent[axis] / gridLevel.maximumParticleDiameter;
                    axisCellCount = static_cast<int>(std::min<Real>(
                        extentToDiameterRatio, SpatialGridStorage::k_maximumGridCellCountPerAxis));
                }
                gridLevel.cellCountsPerAxis[axis] = axisCellCount;
                // expandCollapsedGridAxes gives even a collapsed axis a positive width for coordinate mapping.
                gridLevel.inverseCellSize[axis] = static_cast<Real>(axisCellCount) / gridExtent[axis];
            }
            if (!isFinite(gridLevel.inverseCellSize))
            {
                throw std::invalid_argument("Spatial-grid reciprocal cell dimensions must be finite.");
            }
        }
    } // namespace

#if FUNDEMGAMMA_HAS_CUDA
    void SpatialGridStorage::upload(cudaStream_t stream)
    {
        cells_.upload(stream);
        sortedParticles_.upload(stream);
        for (int gridLevelIndex = 0; gridLevelIndex < gridLevelCount_; ++gridLevelIndex)
        {
            gridLevels_[gridLevelIndex].cellRowEnd = hostCellRowEnd(gridLevelIndex);
        }
        particleIndicesByGridLevel_.upload(stream);
    }
#endif

    const GridCellStorage& SpatialGridStorage::cells() const noexcept
    {
        return cells_;
    }

    const SortedGridParticleStorage& SpatialGridStorage::sortedParticles() const noexcept
    {
        return sortedParticles_;
    }

    const Vec3& SpatialGridStorage::minimumBoundary() const noexcept
    {
        return minimumBoundary_;
    }

    const Vec3& SpatialGridStorage::maximumBoundary() const noexcept
    {
        return maximumBoundary_;
    }

    const SpatialGridStorage::GridLevel& SpatialGridStorage::gridLevel(int gridLevelIndex) const
    {
        if (gridLevelIndex < 0 || gridLevelIndex >= gridLevelCount_)
        {
            throw std::out_of_range("Spatial-grid level index is outside the configured grid levels.");
        }
        return gridLevels_[gridLevelIndex];
    }

    void SpatialGridStorage::build(
        const SphereStorage& spheres,
        const Vec3& minimumBoundary,
        const Vec3& maximumBoundary)
    {
        buildAdaptiveGridLevels(spheres, minimumBoundary, maximumBoundary, [](const Sphere& sphere)
        {
            return std::pair{sphere.radius(), sphere.radius()};
        });
    }

    void SpatialGridStorage::build(
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const Vec3& minimumBoundary,
        const Vec3& maximumBoundary)
    {
        buildAdaptiveGridLevels(levelSetParticles, minimumBoundary, maximumBoundary, [&](const LevelSetParticle& particle)
        {
            const auto& geometry = geometries.geometry(particle.geometryIndex());
            return std::pair{geometry.boundingRadius(), geometry.searchBoundingRadius()};
        });
    }

    int SpatialGridStorage::gridLevelCount() const noexcept
    {
        return gridLevelCount_;
    }

    std::size_t SpatialGridStorage::particleCount() const noexcept
    {
        return sortedParticles_.size();
    }

    int SpatialGridStorage::particleCount(int gridLevelIndex) const
    {
        const GridLevel& selectedGridLevel = gridLevel(gridLevelIndex);
        return selectedGridLevel.sortedParticleRowEnd - selectedGridLevel.sortedParticleRowBegin;
    }

    int SpatialGridStorage::cellCount() const noexcept
    {
        int cellCount = 0;
        for (int gridLevelIndex = 0; gridLevelIndex < gridLevelCount_; ++gridLevelIndex)
        {
            cellCount += gridLevels_[gridLevelIndex].cellRowEnd - gridLevels_[gridLevelIndex].cellRowBegin;
        }
        return cellCount;
    }

    int SpatialGridStorage::cellCount(int gridLevelIndex) const
    {
        const GridLevel& selectedGridLevel = gridLevel(gridLevelIndex);
        return selectedGridLevel.cellRowEnd - selectedGridLevel.cellRowBegin;
    }

    int SpatialGridStorage::hostCellRowEnd(int gridLevelIndex) const
    {
        const auto& gridLevel = this->gridLevel(gridLevelIndex);
        if (gridLevel.sortedParticleRowBegin == gridLevel.sortedParticleRowEnd)
        {
            return gridLevel.cellRowBegin;
        }
        // The host occupied prefix remains available even after a GPU mapping update.
        const auto* firstGridCell = &cells_.host(gridLevel.cellRowBegin);
        const auto* reservedCellsEnd = firstGridCell + (gridLevel.sortedParticleRowEnd - gridLevel.sortedParticleRowBegin);
        const auto* occupiedCellsEnd = std::partition_point(firstGridCell, reservedCellsEnd, [](const GridCell& cell)
        {
            return cell.cellHash() >= 0;
        });
        return gridLevel.cellRowBegin + static_cast<int>(occupiedCellsEnd - firstGridCell);
    }

#if FUNDEMGAMMA_HAS_CUDA
    SpatialGridStorage::SpatialGridView SpatialGridStorage::readOnlyDevice() const
    {
        SpatialGridView view{cells_.readOnlyDevice(), sortedParticles_.readOnlyDevice(),
                             minimumBoundary_, {}, gridLevelCount_};
        std::copy_n(gridLevels_, gridLevelCount_, view.gridLevels);
        return view;
    }
#endif

    template <class t_particleStorage, class t_readParticleRadii>
    void SpatialGridStorage::buildAdaptiveGridLevels(
        const t_particleStorage& particles,
        const Vec3& minimumBoundary,
        const Vec3& maximumBoundary,
        t_readParticleRadii readParticleRadii)
    {
        const int particleCount = convertParticleCountToInt(particles.size());
        Real minimumFiniteDiameter = std::numeric_limits<Real>::infinity();
        Real maximumFiniteDiameter = 0;
        Real maximumFixedDiameter = 0;
        bool containsMobileParticles = false;
        bool containsFixedParticles = false;
        for (int particleIndex = 0; particleIndex < particleCount; ++particleIndex)
        {
            const auto& particle = particles.host(particleIndex);
            const Real boundingRadius = readParticleRadii(particle).first;
            const Real diameter = getParticleDiameter(boundingRadius);
            const Real inverseMass = particle.inverseMass();
            if (!isFinite(inverseMass) || inverseMass < 0)
            {
                throw std::invalid_argument("Spatial-grid inverse mass must be finite and nonnegative.");
            }
            if (inverseMass == 0)
            {
                containsFixedParticles = true;
                maximumFixedDiameter = std::max(maximumFixedDiameter, diameter);
            }
            else
            {
                containsMobileParticles = true;
                maximumFiniteDiameter = std::max(maximumFiniteDiameter, diameter);
                if (diameter > 0)
                {
                    minimumFiniteDiameter = std::min(minimumFiniteDiameter, diameter);
                }
            }
        }

        GridLevel gridLevels[k_maximumGridLevelCount]{};
        int finiteMassGridLevelCount = containsMobileParticles ? 1 : 0;
        // Band limits assign particles to levels before the actual maximum diameter sizes each level.
        std::array<Real, k_maximumGridLevelCount> upperBandDiameters{};
        if (maximumFiniteDiameter > 0)
        {
            // Only positive diameters enter the minimum.
            const Real diameterRatio = maximumFiniteDiameter / minimumFiniteDiameter;
            finiteMassGridLevelCount = diameterRatio <= 4 ? 1 : (diameterRatio <= 16 ? 2 : 3);
            if (finiteMassGridLevelCount == 2)
            {
                upperBandDiameters[0] = minimumFiniteDiameter * std::sqrt(diameterRatio);
            }
            else if (finiteMassGridLevelCount == 3)
            {
                // Three levels require a diameter ratio above 16, so its cube root is positive.
                const Real bandRatio = std::cbrt(diameterRatio);
                upperBandDiameters[0] = minimumFiniteDiameter * bandRatio;
                upperBandDiameters[1] = maximumFiniteDiameter / bandRatio;
            }
        }
        if (containsFixedParticles)
        {
            gridLevels[finiteMassGridLevelCount].isFixedParticleGridLevel = true;
        }
        const int gridLevelCount = std::max(1, finiteMassGridLevelCount + static_cast<int>(containsFixedParticles));
        const Vec3 expandedMaximumBoundary = expandCollapsedGridAxes(
            minimumBoundary, maximumBoundary, std::max(maximumFiniteDiameter, maximumFixedDiameter));
        const Vec3 domainExtent = maximumBoundary - minimumBoundary;
        const Vec3 gridExtent = expandedMaximumBoundary - minimumBoundary;
        std::array<std::vector<int>, k_maximumGridLevelCount> particleIndicesByGridLevel;
        for (int particleIndex = 0; particleIndex < particleCount; ++particleIndex)
        {
            const auto& particle = particles.host(particleIndex);
            const auto [particleRadius, searchRadius] = readParticleRadii(particle);
            const Real diameter = 2 * particleRadius;
            int gridLevelIndex = finiteMassGridLevelCount;
            if (particle.inverseMass() != 0)
            {
                gridLevelIndex = 0;
                while (gridLevelIndex + 1 < finiteMassGridLevelCount &&
                       diameter > upperBandDiameters[gridLevelIndex])
                {
                    ++gridLevelIndex;
                }
            }
            auto& gridLevel = gridLevels[gridLevelIndex];
            gridLevel.maximumParticleDiameter = std::max(gridLevel.maximumParticleDiameter, diameter);
            gridLevel.maximumSearchRadius = std::max(gridLevel.maximumSearchRadius, searchRadius);
            particleIndicesByGridLevel[gridLevelIndex].push_back(particleIndex);
        }

        std::vector<SortedGridParticle> sortedGridParticles;
        sortedGridParticles.reserve(particleCount);
        for (int gridLevelIndex = 0; gridLevelIndex < gridLevelCount; ++gridLevelIndex)
        {
            auto& gridLevel = gridLevels[gridLevelIndex];
            configureGridLevelCells(gridLevel, domainExtent, gridExtent);
            gridLevel.sortedParticleRowBegin = static_cast<int>(sortedGridParticles.size());
            for (const int particleIndex : particleIndicesByGridLevel[gridLevelIndex])
            {
                sortedGridParticles.emplace_back().setParticleIndex(particleIndex);
            }
            gridLevel.sortedParticleRowEnd = static_cast<int>(sortedGridParticles.size());
            gridLevel.cellRowBegin = gridLevel.sortedParticleRowBegin;
            gridLevel.cellRowEnd = gridLevel.cellRowBegin;
        }
        std::vector<GridCell> cellRows(particleCount);
        std::vector<SortedGridParticle> gridLevelParticles = sortedGridParticles;
        cells_.replaceHostRows(std::move(cellRows));
        sortedParticles_.replaceHostRows(std::move(sortedGridParticles));
        particleIndicesByGridLevel_.replaceHostRows(std::move(gridLevelParticles));
        minimumBoundary_ = minimumBoundary;
        maximumBoundary_ = expandedMaximumBoundary;
        std::copy_n(gridLevels, k_maximumGridLevelCount, gridLevels_);
        gridLevelCount_ = gridLevelCount;
    }
} // namespace fundem
