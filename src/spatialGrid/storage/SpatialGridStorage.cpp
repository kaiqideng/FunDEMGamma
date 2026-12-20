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
        Real computeParticleBoundingDiameter(Real particleBoundingRadius)
        {
            if (!isFinite(particleBoundingRadius) || particleBoundingRadius < 0)
            {
                throw std::invalid_argument("Spatial-grid particle radius must be finite and nonnegative.");
            }
            return 2 * particleBoundingRadius;
        }

        /// Expands zero-width axes so particle coordinates can be mapped to a nonempty grid.
        Vec3
        expandCollapsedSpatialGridAxes(const Vec3& minimumBoundary, Vec3 maximumBoundary, Real maximumParticleDiameter)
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
                    maximumBoundary[axis] =
                        minimumBoundary[axis] + (maximumParticleDiameter > 0 ? maximumParticleDiameter : 1);
                    if (maximumBoundary[axis] == minimumBoundary[axis])
                    {
                        maximumBoundary[axis] = std::nextafter(minimumBoundary[axis], std::numeric_limits<Real>::infinity());
                    }
                }
                const Real axisExtent = maximumBoundary[axis] - minimumBoundary[axis];
                if (!isFinite(axisExtent) || axisExtent <= 0)
                {
                    throw std::invalid_argument("Spatial-grid extents must be finite and positive.");
                }
            }
            return maximumBoundary;
        }

        /// Configures cell counts and inverse cell widths along each axis.
        void configureSpatialGridLevelCells(
            SpatialGridStorage::GridLevel& spatialGridLevel,
            const Vec3& initialDomainExtent,
            const Vec3& expandedSpatialGridExtent)
        {
            for (int axis = 0; axis < 3; ++axis)
            {
                int spatialCellCountOnAxis = 1;
                // A domain axis shorter than a cell, including a collapsed axis, occupies one cell on every level.
                if (spatialGridLevel.maximumParticleDiameter_ > 0 &&
                    initialDomainExtent[axis] > spatialGridLevel.maximumParticleDiameter_)
                {
                    const Real extentToDiameterRatio =
                        initialDomainExtent[axis] / spatialGridLevel.maximumParticleDiameter_;
                    spatialCellCountOnAxis = static_cast<int>(std::min<Real>(
                        extentToDiameterRatio, SpatialGridStorage::k_maximumGridCellCountPerAxis));
                }
                spatialGridLevel.cellCountsPerAxis_[axis] = spatialCellCountOnAxis;
                // expandCollapsedSpatialGridAxes gives even a collapsed axis a positive width for coordinate mapping.
                spatialGridLevel.inverseCellSize_[axis] =
                    static_cast<Real>(spatialCellCountOnAxis) / expandedSpatialGridExtent[axis];
            }
            if (!isFinite(spatialGridLevel.inverseCellSize_))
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
        for (int spatialGridLevelIndex = 0; spatialGridLevelIndex < gridLevelCount_; ++spatialGridLevelIndex)
        {
            gridLevels_[spatialGridLevelIndex].cellRowEnd_ = cellRowEndHost(spatialGridLevelIndex);
        }
        particleIndicesInSpatialGridLevelOrder_.upload(stream);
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

    const SpatialGridStorage::GridLevel& SpatialGridStorage::gridLevel(int spatialGridLevelIndex) const
    {
        if (spatialGridLevelIndex < 0 || spatialGridLevelIndex >= gridLevelCount_)
        {
            throw std::out_of_range("Spatial-grid level index is outside the configured grid levels.");
        }
        return gridLevels_[spatialGridLevelIndex];
    }

    void SpatialGridStorage::build(
        const SphereStorage& spheres,
        const Vec3& minimumBoundary,
        const Vec3& maximumBoundary)
    {
        buildAdaptiveSpatialGridLevels(spheres, minimumBoundary, maximumBoundary, [](const Sphere& sphere)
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
        buildAdaptiveSpatialGridLevels(levelSetParticles,
                                       minimumBoundary,
                                       maximumBoundary,
                                       [&](const LevelSetParticle& particle)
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

    int SpatialGridStorage::particleCount(int spatialGridLevelIndex) const
    {
        const GridLevel& selectedSpatialGridLevel = gridLevel(spatialGridLevelIndex);
        return selectedSpatialGridLevel.sortedParticleRowEnd_ - selectedSpatialGridLevel.sortedParticleRowBegin_;
    }

    int SpatialGridStorage::cellCount() const noexcept
    {
        int occupiedSpatialCellCount = 0;
        for (int spatialGridLevelIndex = 0; spatialGridLevelIndex < gridLevelCount_; ++spatialGridLevelIndex)
        {
            occupiedSpatialCellCount +=
                gridLevels_[spatialGridLevelIndex].cellRowEnd_ - gridLevels_[spatialGridLevelIndex].cellRowBegin_;
        }
        return occupiedSpatialCellCount;
    }

    int SpatialGridStorage::cellCount(int spatialGridLevelIndex) const
    {
        const GridLevel& selectedSpatialGridLevel = gridLevel(spatialGridLevelIndex);
        return selectedSpatialGridLevel.cellRowEnd_ - selectedSpatialGridLevel.cellRowBegin_;
    }

    int SpatialGridStorage::cellRowEndHost(int spatialGridLevelIndex) const
    {
        const auto& spatialGridLevel = this->gridLevel(spatialGridLevelIndex);
        if (spatialGridLevel.sortedParticleRowBegin_ == spatialGridLevel.sortedParticleRowEnd_)
        {
            return spatialGridLevel.cellRowBegin_;
        }
        // The host occupied prefix remains available even after a GPU mapping update.
        const auto* firstSpatialCell = &cells_.host(spatialGridLevel.cellRowBegin_);
        const auto* reservedSpatialCellsEnd =
            firstSpatialCell + (spatialGridLevel.sortedParticleRowEnd_ - spatialGridLevel.sortedParticleRowBegin_);
        const auto* occupiedSpatialCellsEnd = std::partition_point(firstSpatialCell,
                                                                   reservedSpatialCellsEnd,
                                                                   [](const GridCell& spatialCell)
                                                                   {
                                                                       return spatialCell.cellHash() >= 0;
                                                                   });
        return spatialGridLevel.cellRowBegin_ + static_cast<int>(occupiedSpatialCellsEnd - firstSpatialCell);
    }

#if FUNDEMGAMMA_HAS_CUDA
    SpatialGridStorage::SpatialGridView SpatialGridStorage::readOnlyDevice() const
    {
        SpatialGridView spatialGridView{cells_.readOnlyDevice(), sortedParticles_.readOnlyDevice(),
                             minimumBoundary_, {}, gridLevelCount_};
        std::copy_n(gridLevels_, gridLevelCount_, spatialGridView.gridLevels_);
        return spatialGridView;
    }
#endif

    template <class t_particleStorage, class t_readParticleRadii>
    void SpatialGridStorage::buildAdaptiveSpatialGridLevels(
        const t_particleStorage& particles,
        const Vec3& minimumBoundary,
        const Vec3& maximumBoundary,
        t_readParticleRadii readParticleRadii)
    {
        const int particleCount = convertParticleCountToInt(particles.size());
        Real minimumMobileDiameter = std::numeric_limits<Real>::infinity();
        Real maximumMobileDiameter = 0;
        Real maximumFixedDiameter = 0;
        bool containsMobileParticles = false;
        bool containsFixedParticles = false;
        for (int particleIndex = 0; particleIndex < particleCount; ++particleIndex)
        {
            const auto& particle = particles.host(particleIndex);
            const Real boundingRadius = readParticleRadii(particle).first;
            const Real particleDiameter = computeParticleBoundingDiameter(boundingRadius);
            const Real inverseMass = particle.inverseMass();
            if (!isFinite(inverseMass) || inverseMass < 0)
            {
                throw std::invalid_argument("Spatial-grid inverse mass must be finite and nonnegative.");
            }
            if (inverseMass == 0)
            {
                containsFixedParticles = true;
                maximumFixedDiameter = std::max(maximumFixedDiameter, particleDiameter);
            }
            else
            {
                containsMobileParticles = true;
                maximumMobileDiameter = std::max(maximumMobileDiameter, particleDiameter);
                if (particleDiameter > 0)
                {
                    minimumMobileDiameter = std::min(minimumMobileDiameter, particleDiameter);
                }
            }
        }

        GridLevel spatialGridLevels[k_maximumGridLevelCount]{};
        int mobileSpatialGridLevelCount = containsMobileParticles ? 1 : 0;
        // Band limits assign particles to levels before the actual maximum diameter sizes each level.
        std::array<Real, k_maximumGridLevelCount> upperDiameterByLevel{};
        if (maximumMobileDiameter > 0)
        {
            // Only positive diameters enter the minimum.
            const Real diameterRatio = maximumMobileDiameter / minimumMobileDiameter;
            mobileSpatialGridLevelCount = diameterRatio <= 4 ? 1 : (diameterRatio <= 16 ? 2 : 3);
            if (mobileSpatialGridLevelCount == 2)
            {
                upperDiameterByLevel[0] = minimumMobileDiameter * std::sqrt(diameterRatio);
            }
            else if (mobileSpatialGridLevelCount == 3)
            {
                // Three levels require a diameter ratio above 16, so its cube root is positive.
                const Real bandRatio = std::cbrt(diameterRatio);
                upperDiameterByLevel[0] = minimumMobileDiameter * bandRatio;
                upperDiameterByLevel[1] = maximumMobileDiameter / bandRatio;
            }
        }
        if (containsFixedParticles)
        {
            spatialGridLevels[mobileSpatialGridLevelCount].isFixedParticleGridLevel_ = true;
        }
        const int spatialGridLevelCount =
            std::max(1, mobileSpatialGridLevelCount + static_cast<int>(containsFixedParticles));
        const Vec3 expandedMaximumBoundary = expandCollapsedSpatialGridAxes(
            minimumBoundary, maximumBoundary, std::max(maximumMobileDiameter, maximumFixedDiameter));
        const Vec3 initialDomainExtent = maximumBoundary - minimumBoundary;
        const Vec3 expandedSpatialGridExtent = expandedMaximumBoundary - minimumBoundary;
        std::array<std::vector<int>, k_maximumGridLevelCount> particleIndicesBySpatialGridLevel;
        for (int particleIndex = 0; particleIndex < particleCount; ++particleIndex)
        {
            const auto& particle = particles.host(particleIndex);
            const auto [particleBoundingRadius, particleSearchRadius] = readParticleRadii(particle);
            const Real particleDiameter = 2 * particleBoundingRadius;
            int spatialGridLevelIndex = mobileSpatialGridLevelCount;
            if (particle.inverseMass() != 0)
            {
                spatialGridLevelIndex = 0;
                while (spatialGridLevelIndex + 1 < mobileSpatialGridLevelCount &&
                       particleDiameter > upperDiameterByLevel[spatialGridLevelIndex])
                {
                    ++spatialGridLevelIndex;
                }
            }
            auto& spatialGridLevel = spatialGridLevels[spatialGridLevelIndex];
            spatialGridLevel.maximumParticleDiameter_ =
                std::max(spatialGridLevel.maximumParticleDiameter_, particleDiameter);
            spatialGridLevel.maximumSearchRadius_ =
                std::max(spatialGridLevel.maximumSearchRadius_, particleSearchRadius);
            particleIndicesBySpatialGridLevel[spatialGridLevelIndex].push_back(particleIndex);
        }

        std::vector<SortedGridParticle> sortedGridParticles;
        sortedGridParticles.reserve(particleCount);
        std::vector<int> particleIndicesInSpatialGridLevelOrder;
        particleIndicesInSpatialGridLevelOrder.reserve(particleCount);
        for (int spatialGridLevelIndex = 0; spatialGridLevelIndex < spatialGridLevelCount; ++spatialGridLevelIndex)
        {
            auto& spatialGridLevel = spatialGridLevels[spatialGridLevelIndex];
            configureSpatialGridLevelCells(spatialGridLevel, initialDomainExtent, expandedSpatialGridExtent);
            spatialGridLevel.sortedParticleRowBegin_ = static_cast<int>(sortedGridParticles.size());
            for (const int particleIndex : particleIndicesBySpatialGridLevel[spatialGridLevelIndex])
            {
                sortedGridParticles.emplace_back().setParticleIndex(particleIndex);
                particleIndicesInSpatialGridLevelOrder.push_back(particleIndex);
            }
            spatialGridLevel.sortedParticleRowEnd_ = static_cast<int>(sortedGridParticles.size());
            spatialGridLevel.cellRowBegin_ = spatialGridLevel.sortedParticleRowBegin_;
            spatialGridLevel.cellRowEnd_ = spatialGridLevel.cellRowBegin_;
        }
        std::vector<GridCell> spatialCellRows(particleCount);
        cells_.replaceRowsHost(std::move(spatialCellRows));
        sortedParticles_.replaceRowsHost(std::move(sortedGridParticles));
        particleIndicesInSpatialGridLevelOrder_.replaceRowsHost(std::move(particleIndicesInSpatialGridLevelOrder));
        minimumBoundary_ = minimumBoundary;
        maximumBoundary_ = expandedMaximumBoundary;
        std::copy_n(spatialGridLevels, k_maximumGridLevelCount, gridLevels_);
        gridLevelCount_ = spatialGridLevelCount;
    }
} // namespace fundem
