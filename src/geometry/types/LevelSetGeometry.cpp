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
        bool hasGridCells(const FixedArray<int, 3>& gridNodeCountsPerAxis) noexcept
        {
            return gridNodeCountsPerAxis[0] >= 2 && gridNodeCountsPerAxis[1] >= 2 && gridNodeCountsPerAxis[2] >= 2;
        }
    } // namespace

    void LevelSetGeometry::setGrid(
        const Vec3& gridOrigin,
        const FixedArray<int, 3>& gridNodeCountsPerAxis,
        Real gridSpacing) noexcept
    {
        gridOrigin_ = gridOrigin;
        gridNodeCountsPerAxis_ = gridNodeCountsPerAxis;
        gridSpacing_ = gridSpacing;
        // A zero spacing has an infinite reciprocal, which isValid() rejects.
        inverseGridSpacing_ = gridSpacing == 0 ? std::copysign(std::numeric_limits<Real>::infinity(), gridSpacing) : 1 / gridSpacing;

        Vec3 farthestCorner;
        for (int axis = 0; axis < 3; ++axis)
        {
            const Real lastNodeIndex = static_cast<Real>(gridNodeCountsPerAxis[axis]) - 1;
            const Real lastNodePosition = std::fma(lastNodeIndex, gridSpacing, gridOrigin[axis]);
            farthestCorner[axis] = detail::max(std::abs(gridOrigin[axis]), std::abs(lastNodePosition));
        }
        // Use the physical grid faces and pad their enclosing radius for rounding.
        const Real gridRadius = std::hypot(farthestCorner.x, farthestCorner.y, farthestCorner.z);
        constexpr Real k_gridRadiusRoundoff = 16 * std::numeric_limits<Real>::epsilon();
        gridBoundingRadius_ = gridRadius * (1 + k_gridRadiusRoundoff);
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

    void LevelSetGeometry::setVerletEnvelope(
        const FixedArray<Real, 4>& bounds, LevelSetVerletEnvelopeAxis axis, Real boundingRadius) noexcept
    {
        verletEnvelopeAxis_ = axis;
        verletEnvelopeBounds_ = axis == LevelSetVerletEnvelopeAxis::None ? FixedArray<Real, 4>{} : bounds;
        verletEnvelopeBoundingRadius_ = axis == LevelSetVerletEnvelopeAxis::None ? 0 : boundingRadius;
    }

    void LevelSetGeometry::setSphereContactEnvelopeBounds(const FixedArray<Real, 4>& bounds) noexcept
    {
        sphereContactEnvelopeBounds_ = bounds;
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
            !isFinite(boundingRadius_) || boundingRadius_ < 0 || !isFinite(searchBoundingRadius_) || searchBoundingRadius_ < 0 ||
            !isFinite(gridBoundingRadius_) || gridBoundingRadius_ < 0 ||
            !isValidLevelSetVerletEnvelopeAxis(verletEnvelopeAxis_))
        {
            return false;
        }
        if (verletEnvelopeAxis_ != LevelSetVerletEnvelopeAxis::None)
        {
            const auto& bounds = verletEnvelopeBounds_;
            const Real maximumAxialDistance = detail::max(detail::abs(bounds[2]), detail::abs(bounds[3]));
            if (!isFinite(bounds[0]) || !isFinite(bounds[1]) || !isFinite(bounds[2]) || !isFinite(bounds[3]) ||
                bounds[0] < 0 || bounds[0] > bounds[1] || bounds[2] > bounds[3] ||
                !isFinite(verletEnvelopeBoundingRadius_) ||
                verletEnvelopeBoundingRadius_ < std::hypot(bounds[1], maximumAxialDistance))
            {
                return false;
            }
        }
        if (sphereContactEnvelopeBounds_ != k_emptyLevelSetVerletEnvelopeBounds)
        {
            const auto& bounds = sphereContactEnvelopeBounds_;
            if (verletEnvelopeAxis_ == LevelSetVerletEnvelopeAxis::None ||
                !isFinite(bounds[0]) || !isFinite(bounds[1]) || !isFinite(bounds[2]) || !isFinite(bounds[3]) ||
                bounds[0] < 0 || bounds[0] > bounds[1] || bounds[2] > bounds[3])
            {
                return false;
            }
        }
        if (volume_ == 0)
        {
            return unitDensityInertiaTensor_ == Mat3::zero();
        }
        return isFinite(volume_) && volume_ > 0 && isSymmetricPositiveDefinite(unitDensityInertiaTensor_);
    }
} // namespace fundem
