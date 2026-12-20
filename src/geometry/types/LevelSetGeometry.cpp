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
        /// Checks that at least one interpolation cell fits along each SDF grid axis.
        bool hasSdfGridCells(const FixedArray<int, 3>& sdfGridNodeCountsPerAxis) noexcept
        {
            return sdfGridNodeCountsPerAxis[0] >= 2 && sdfGridNodeCountsPerAxis[1] >= 2 &&
                   sdfGridNodeCountsPerAxis[2] >= 2;
        }
    } // namespace

    void LevelSetGeometry::setGrid(
        const Vec3& sdfGridOrigin,
        const FixedArray<int, 3>& sdfGridNodeCountsPerAxis,
        Real sdfGridSpacing) noexcept
    {
        sdfGridOrigin_ = sdfGridOrigin;
        sdfGridNodeCountsPerAxis_ = sdfGridNodeCountsPerAxis;
        sdfGridSpacing_ = sdfGridSpacing;
        // A zero spacing has an infinite reciprocal, which isValid() rejects.
        inverseSdfGridSpacing_ = sdfGridSpacing == 0
                                     ? std::copysign(std::numeric_limits<Real>::infinity(), sdfGridSpacing)
                                     : 1 / sdfGridSpacing;

        Vec3 farthestSdfGridCorner;
        for (int axis = 0; axis < 3; ++axis)
        {
            const Real lastSdfGridNodeIndex = static_cast<Real>(sdfGridNodeCountsPerAxis[axis]) - 1;
            const Real lastSdfGridNodePosition = std::fma(lastSdfGridNodeIndex, sdfGridSpacing, sdfGridOrigin[axis]);
            farthestSdfGridCorner[axis] = detail::max(std::abs(sdfGridOrigin[axis]), std::abs(lastSdfGridNodePosition));
        }
        // Use the physical SDF grid faces and pad their enclosing radius for rounding.
        const Real sdfGridRadius =
            std::hypot(farthestSdfGridCorner.x, farthestSdfGridCorner.y, farthestSdfGridCorner.z);
        constexpr Real k_sdfGridRadiusRoundoff = 16 * std::numeric_limits<Real>::epsilon();
        sdfGridBoundingRadius_ = sdfGridRadius * (1 + k_sdfGridRadiusRoundoff);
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

    void LevelSetGeometry::setBoundingRadius(Real surfaceNodeBoundingRadius) noexcept
    {
        surfaceNodeBoundingRadius_ = surfaceNodeBoundingRadius;
    }

    void LevelSetGeometry::setSearchBoundingRadius(Real searchBoundingRadius) noexcept
    {
        searchBoundingRadius_ = searchBoundingRadius;
    }

    void LevelSetGeometry::setVerletEnvelope(const FixedArray<Real, 4>& envelopeBounds,
                                             LevelSetVerletEnvelopeAxis envelopeAxis,
                                             Real envelopeBoundingRadius) noexcept
    {
        verletEnvelopeAxis_ = envelopeAxis;
        verletEnvelopeBounds_ =
            envelopeAxis == LevelSetVerletEnvelopeAxis::None ? FixedArray<Real, 4>{} : envelopeBounds;
        verletEnvelopeBoundingRadius_ = envelopeAxis == LevelSetVerletEnvelopeAxis::None ? 0 : envelopeBoundingRadius;
    }

    void LevelSetGeometry::setSphereContactEnvelopeBounds(const FixedArray<Real, 4>& envelopeBounds) noexcept
    {
        sphereContactEnvelopeBounds_ = envelopeBounds;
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
        if (!isFinite(sdfGridOrigin_) || !hasSdfGridCells(sdfGridNodeCountsPerAxis_) || !isFinite(sdfGridSpacing_) ||
            sdfGridSpacing_ <= 0 || !isFinite(inverseSdfGridSpacing_) || inverseSdfGridSpacing_ <= 0 ||
            signedDistanceOffset_ < 0 || surfaceNodeOffset_ < 0 || surfaceTriangleOffset_ < 0 ||
            !isFinite(surfaceNodeBoundingRadius_) || surfaceNodeBoundingRadius_ < 0 ||
            !isFinite(searchBoundingRadius_) || searchBoundingRadius_ < 0 || !isFinite(sdfGridBoundingRadius_) ||
            sdfGridBoundingRadius_ < 0 || !isValidLevelSetVerletEnvelopeAxis(verletEnvelopeAxis_))
        {
            return false;
        }
        if (verletEnvelopeAxis_ != LevelSetVerletEnvelopeAxis::None)
        {
            const auto& verletEnvelopeBounds = verletEnvelopeBounds_;
            const Real maximumAxialDistance =
                detail::max(detail::abs(verletEnvelopeBounds[2]), detail::abs(verletEnvelopeBounds[3]));
            if (!isFinite(verletEnvelopeBounds[0]) || !isFinite(verletEnvelopeBounds[1]) ||
                !isFinite(verletEnvelopeBounds[2]) || !isFinite(verletEnvelopeBounds[3]) ||
                verletEnvelopeBounds[0] < 0 || verletEnvelopeBounds[0] > verletEnvelopeBounds[1] ||
                verletEnvelopeBounds[2] > verletEnvelopeBounds[3] || !isFinite(verletEnvelopeBoundingRadius_) ||
                verletEnvelopeBoundingRadius_ < std::hypot(verletEnvelopeBounds[1], maximumAxialDistance))
            {
                return false;
            }
        }
        if (sphereContactEnvelopeBounds_ != k_emptyLevelSetVerletEnvelopeBounds)
        {
            const auto& sphereContactEnvelopeBounds = sphereContactEnvelopeBounds_;
            if (verletEnvelopeAxis_ == LevelSetVerletEnvelopeAxis::None || !isFinite(sphereContactEnvelopeBounds[0]) ||
                !isFinite(sphereContactEnvelopeBounds[1]) || !isFinite(sphereContactEnvelopeBounds[2]) ||
                !isFinite(sphereContactEnvelopeBounds[3]) || sphereContactEnvelopeBounds[0] < 0 ||
                sphereContactEnvelopeBounds[0] > sphereContactEnvelopeBounds[1] ||
                sphereContactEnvelopeBounds[2] > sphereContactEnvelopeBounds[3])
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
