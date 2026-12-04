/// @file LevelSetGeometry.cpp
#include "LevelSetGeometry.h"

#include "math/Constants.h"
#include "math/Mat3.h"
#include "math/Vec3.h"

#include <cmath>
#include <limits>

namespace fundem
{
    namespace
    {
        /// Checks that at least one interpolation cell fits along each grid axis.
        bool hasGridCells(const cuda::std::array<int, 3>& gridNodeCountsPerAxis) noexcept
        {
            return gridNodeCountsPerAxis[0] >= 2 && gridNodeCountsPerAxis[1] >= 2 && gridNodeCountsPerAxis[2] >= 2;
        }
    } // namespace

    void LevelSetGeometry::setGrid(
        const Vec3& gridOrigin,
        const cuda::std::array<int, 3>& gridNodeCountsPerAxis,
        Real gridSpacing) noexcept
    {
        gridOrigin_ = gridOrigin;
        gridNodeCountsPerAxis_ = gridNodeCountsPerAxis;
        gridSpacing_ = gridSpacing;
        // A zero spacing has an infinite reciprocal, which isValid() rejects.
        inverseGridSpacing_ = gridSpacing == 0 ? std::copysign(std::numeric_limits<Real>::infinity(), gridSpacing) : 1 / gridSpacing;
    }

    void LevelSetGeometry::setSignedDistanceOffset(int signedDistanceOffset) noexcept
    {
        signedDistanceOffset_ = signedDistanceOffset;
    }

    void LevelSetGeometry::setSurfaceNodeOffset(int surfaceNodeOffset) noexcept
    {
        surfaceNodeOffset_ = surfaceNodeOffset;
    }

    void LevelSetGeometry::setSurfaceTriangleOffset(int surfaceTriangleOffset) noexcept
    {
        surfaceTriangleOffset_ = surfaceTriangleOffset;
    }

    void LevelSetGeometry::setBoundingRadius(Real boundingRadius) noexcept
    {
        boundingRadius_ = boundingRadius;
    }

    void LevelSetGeometry::setSearchBoundingRadius(Real searchBoundingRadius) noexcept
    {
        searchBoundingRadius_ = searchBoundingRadius;
    }

    void LevelSetGeometry::setVolume(Real volume) noexcept
    {
        volume_ = volume;
    }

    void LevelSetGeometry::setUnitDensityInertiaTensor(const Mat3& unitDensityInertiaTensor) noexcept
    {
        unitDensityInertiaTensor_ = unitDensityInertiaTensor;
    }

    bool LevelSetGeometry::isValid() const noexcept
    {
        if (!isFinite(gridOrigin_) || !hasGridCells(gridNodeCountsPerAxis_) ||
            !isFinite(gridSpacing_) || gridSpacing_ <= 0 || !isFinite(inverseGridSpacing_) || inverseGridSpacing_ <= 0 ||
            signedDistanceOffset_ < 0 || surfaceNodeOffset_ < 0 || surfaceTriangleOffset_ < 0 ||
            !isFinite(boundingRadius_) || boundingRadius_ < 0 || !isFinite(searchBoundingRadius_) || searchBoundingRadius_ < 0)
        {
            return false;
        }
        if (volume_ == 0)
        {
            return unitDensityInertiaTensor_ == Mat3::zero();
        }
        return isFinite(volume_) && volume_ > 0 && isSymmetricPositiveDefinite(unitDensityInertiaTensor_);
    }
} // namespace fundem
