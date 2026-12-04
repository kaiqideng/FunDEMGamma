/// @file contactDetection.h
#pragma once

#include "math/Constants.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"

#include <cuda/std/array>

#include <limits>

namespace fundem
{
    namespace detail
    {
        inline constexpr Real k_largestCellFraction = 1 - 0.5 * std::numeric_limits<Real>::epsilon();
        inline constexpr Real k_gridFaceRoundoff = 4 * std::numeric_limits<Real>::epsilon();
        inline constexpr Real k_trilinearRoundoff = 12 * std::numeric_limits<Real>::epsilon();
        inline constexpr Real k_squaredRadiusRoundoff = 8 * std::numeric_limits<Real>::epsilon();
    } // namespace detail

    /// Returns whether the mobile master owns this sphere-sphere or level-set pair.
    /// Use physical radii and original particle indices to preserve ownership across grid reconfiguration.
    FUNDEM_MATH_HD constexpr bool isContactPairOwner(
        int masterIndex,
        int slaveIndex,
        Real masterRadius,
        Real slaveRadius,
        Real slaveInverseMass) noexcept
    {
        return slaveInverseMass == 0 || masterRadius < slaveRadius ||
               (masterRadius == slaveRadius && masterIndex < slaveIndex);
    }

    /// Includes touching bounding spheres in the candidate set.
    FUNDEM_MATH_HD constexpr bool hasBoundingSphereOverlap(
        const Vec3& firstPosition,
        const Vec3& secondPosition,
        Real firstRadius,
        Real secondRadius) noexcept
    {
        const Real radiusSum = firstRadius + secondRadius;
        // Allow for rounding in the center difference, dot product and squared radius sum at tangency.
        return distanceSquared(firstPosition, secondPosition) <=
               (radiusSum * radiusSum) * (1 + detail::k_squaredRadiusRoundoff);
    }

    /// Selects a candidate for a mobile level-set master. Physical radii determine ownership;
    /// the slave search radius encloses every region of its field that can contribute a contact.
    FUNDEM_MATH_HD constexpr bool isLevelSetParticleNeighbor(
        const Vec3& masterPosition,
        const Vec3& slavePosition,
        int masterIndex,
        int slaveIndex,
        Real masterRadius,
        Real slaveRadius,
        Real slaveSearchRadius,
        Real slaveInverseMass) noexcept
    {
        return isContactPairOwner(masterIndex, slaveIndex, masterRadius, slaveRadius, slaveInverseMass) &&
               hasBoundingSphereOverlap(masterPosition, slavePosition, masterRadius, slaveSearchRadius);
    }

    /// Returns the pair mass for damping [kg]. Two infinite-mass particles contribute zero.
    FUNDEM_MATH_HD constexpr Real computeEffectiveMass(Real masterInverseMass, Real slaveInverseMass) noexcept
    {
        const Real inverseMassSum = masterInverseMass + slaveInverseMass;
        return inverseMassSum > 0 ? 1 / inverseMassSum : 0;
    }

    /// Assigns the pair mass [kg] by penetrating node area. Pass zero area for a touching node.
    FUNDEM_MATH_HD constexpr Real computeLevelSetNodeEffectiveMass(
        Real pairEffectiveMass,
        Real penetratingNodeArea,
        Real totalPenetratingNodeArea) noexcept
    {
        return totalPenetratingNodeArea > 0 ? pairEffectiveMass * (penetratingNodeArea / totalPenetratingNodeArea) : 0;
    }

    /// Detects touching or penetrating spheres. Coincident centers have no unique normal.
    /// On success, returns the world midpoint of the facing surfaces and the unit normal from slave to master.
    /// On a miss, clears the point, normal, overlap [m] and effective radius [m].
    /// @param[out] point Midpoint of the facing sphere surfaces in world coordinates [m].
    /// @param[out] normal Unit direction from the slave center to the master center.
    /// @param[out] overlap Penetration depth [m].
    /// @param[out] effectiveRadius Reduced sphere radius [m].
    FUNDEM_MATH_HD inline bool detectSphereSphereContact(
        Vec3& point,
        Vec3& normal,
        Real& overlap,
        Real& effectiveRadius,
        const Vec3& masterPosition,
        const Vec3& slavePosition,
        Real masterRadius,
        Real slaveRadius) noexcept
    {
        const Vec3 centerSeparation = masterPosition - slavePosition;
        const Real distanceSquaredBetweenCenters = normSquared(centerSeparation);
        const Real radiusSum = masterRadius + slaveRadius;
        const Real squaredRadiusSum = radiusSum * radiusSum;
        const Real squaredContactLimit = squaredRadiusSum * (1 + detail::k_squaredRadiusRoundoff);
        if (distanceSquaredBetweenCenters == 0 || distanceSquaredBetweenCenters > squaredContactLimit)
        {
            point = normal = Vec3::zero();
            overlap = effectiveRadius = 0;
            return false;
        }

        const Real centerDistance = detail::sqrt(distanceSquaredBetweenCenters);
        // The coincident-center branch above excludes a zero center distance.
        normal = centerSeparation / centerDistance;
        // Distances on either side of tangency can round into this band.
        const Real squaredTangencyLimit = squaredRadiusSum * (1 - detail::k_squaredRadiusRoundoff);
        overlap = distanceSquaredBetweenCenters >= squaredTangencyLimit ? 0 : radiusSum - centerDistance;
        point = slavePosition + (slaveRadius - 0.5 * overlap) * normal;
        // Sphere::isValid() requires both radii to be positive.
        effectiveRadius = masterRadius * slaveRadius / radiusSum;
        return true;
    }

    namespace detail
    {
        /// Signed displacement from a nearby grid node, in units of the grid spacing.
        FUNDEM_MATH_HD inline Real computeOffsetFromLevelSetNode(
            Real position,
            Real origin,
            Real offset,
            Real gridSpacing,
            Real inverseGridSpacing,
            int nodeIndex) noexcept
        {
            if (nodeIndex == 0)
            {
                return offset * inverseGridSpacing;
            }
            // Recover the part of position - origin lost to rounding, by subtracting the larger operand first.
            const Real offsetRoundoff = abs(position) < abs(origin)
                ? position - (offset + origin) : (position - offset) - origin;
            // Subtract the node before rounding the product to retain the subcell displacement.
            const Real offsetFromNode = fma(offset, inverseGridSpacing, -static_cast<Real>(nodeIndex))
                                     + offsetRoundoff * inverseGridSpacing;
            // A translated physical face can round by half an ulp of its absolute position.
            if (abs(offsetFromNode) > k_gridFaceRoundoff * (nodeIndex + abs(position) * inverseGridSpacing))
            {
                return offsetFromNode;
            }
            // Compare against the physical face rounded once from the original spacing.
            const Real nodePosition = fma(static_cast<Real>(nodeIndex), gridSpacing, origin);
            return (position - nodePosition) * inverseGridSpacing;
        }
    } // namespace detail

    /// Finds the interpolation cell for a point in the level set's local frame.
    /// @param[out] cornerIndices Geometry-local sample indices in x-fastest order (000, 100, 010, ..., 111).
    /// @param[out] cellFraction Fractional coordinates within the cell.
    /// Returns false outside the half-open cell domain and leaves both outputs unchanged.
    FUNDEM_MATH_HD inline bool findLevelSetCell(
        int (&cornerIndices)[8],
        Vec3& cellFraction,
        const Vec3& queryLocalPosition,
        const Vec3& gridOrigin,
        const cuda::std::array<int, 3>& gridNodeCountsPerAxis,
        Real gridSpacing,
        Real inverseGridSpacing) noexcept
    {
        const Vec3 offset = queryLocalPosition - gridOrigin;
        const Vec3 gridPosition = offset * inverseGridSpacing;
        int cell[3];
        Vec3 fraction;
        for (int axis = 0; axis < 3; ++axis)
        {
            // Reject remote points before int conversion. An interior point can round to the last node.
            const int lastNode = gridNodeCountsPerAxis[axis] - 1;
            if (!(gridPosition[axis] >= 0 && gridPosition[axis] < gridNodeCountsPerAxis[axis]))
            {
                return false;
            }
            const int nearestNode = static_cast<int>(gridPosition[axis] + 0.5);
            Real fractionAlongAxis = detail::computeOffsetFromLevelSetNode(
                queryLocalPosition[axis], gridOrigin[axis], offset[axis],
                gridSpacing, inverseGridSpacing, nearestNode);
            int cellIndex = nearestNode;
            if (fractionAlongAxis < 0)
            {
                --cellIndex;
                fractionAlongAxis += 1;
                if (fractionAlongAxis == 1)
                {
                    // The query is inside this cell, closer to its upper face than a fraction can represent.
                    fractionAlongAxis = detail::k_largestCellFraction;
                }
            }
            if (cellIndex < 0 || cellIndex >= lastNode)
            {
                return false;
            }
            cell[axis] = cellIndex;
            fraction[axis] = fractionAlongAxis;
        }

        const int x = cell[0];
        const int y = cell[1];
        const int z = cell[2];
        cellFraction = fraction;
        // GeometryStorage::add checks that all samples for this shape fit in the int index range.
        const int rowStride = gridNodeCountsPerAxis[0];
        const int planeStride = rowStride * gridNodeCountsPerAxis[1];
        const int firstCorner = z * planeStride + y * rowStride + x;
        cornerIndices[0] = firstCorner;
        cornerIndices[1] = firstCorner + 1;
        cornerIndices[2] = firstCorner + rowStride;
        cornerIndices[3] = firstCorner + rowStride + 1;
        cornerIndices[4] = firstCorner + planeStride;
        cornerIndices[5] = firstCorner + planeStride + 1;
        cornerIndices[6] = firstCorner + planeStride + rowStride;
        cornerIndices[7] = firstCorner + planeStride + rowStride + 1;
        return true;
    }

    /// Locates the slave interpolation cell for a sphere center or surface node in world coordinates.
    /// Use a query radius of zero for a surface node.
    /// @param[out] cornerIndices Geometry-local sample indices in x-fastest order, unchanged on a miss.
    /// @param[out] cellFraction Fractional coordinates within the cell, unchanged on a miss.
    FUNDEM_MATH_HD inline bool findLevelSetContactCell(
        int (&cornerIndices)[8],
        Vec3& cellFraction,
        const Vec3& queryPosition,
        const Vec3& slavePosition,
        const Quaternion& slaveOrientation,
        const Vec3& gridOrigin,
        const cuda::std::array<int, 3>& gridNodeCountsPerAxis,
        Real gridSpacing,
        Real inverseGridSpacing,
        Real queryRadius,
        Real slaveSearchRadius) noexcept
    {
        if (!hasBoundingSphereOverlap(queryPosition, slavePosition, queryRadius, slaveSearchRadius))
        {
            return false;
        }
        const Vec3 localPosition = inverseRotateUnit(slaveOrientation, queryPosition - slavePosition);
        return findLevelSetCell(
            cornerIndices, cellFraction,
            localPosition, gridOrigin, gridNodeCountsPerAxis,
            gridSpacing, inverseGridSpacing);
    }

    namespace detail
    {
        /// Interpolates signed distance between two cell nodes using the fractional grid coordinate.
        FUNDEM_MATH_HD constexpr Real interpolateDistance(Real first, Real second, Real fraction) noexcept
        {
            // Start from the nearer endpoint so the unused endpoint drops out at a cell face.
            return fraction <= 0.5 ? first + fraction * (second - first)
                                   : second + (1 - fraction) * (first - second);
        }

        /// Samples the trilinear distance and differentiates the same interpolant for the outward world normal.
        /// @param[out] normal World surface normal, zero on a miss.
        /// @param[out] overlap Penetration depth, zero on a miss [m].
        FUNDEM_MATH_HD inline bool sampleLevelSetContact(
            Vec3& normal,
            Real& overlap,
            const Quaternion& levelSetOrientation,
            const Vec3& cellFraction,
            const Real (&cornerDistances)[8],
            Real inverseGridSpacing,
            Real queryRadius) noexcept
        {
            const Real x = cellFraction.x;
            const Real y = cellFraction.y;
            const Real z = cellFraction.z;
            // Interpolate along x on each of the four edges, then along y on the two z faces.
            const Real edge00 = interpolateDistance(cornerDistances[0], cornerDistances[1], x);
            const Real edge10 = interpolateDistance(cornerDistances[2], cornerDistances[3], x);
            const Real edge01 = interpolateDistance(cornerDistances[4], cornerDistances[5], x);
            const Real edge11 = interpolateDistance(cornerDistances[6], cornerDistances[7], x);
            const Real face0 = interpolateDistance(edge00, edge10, y);
            const Real face1 = interpolateDistance(edge01, edge11, y);
            overlap = queryRadius - interpolateDistance(face0, face1, z);
            // Weight both signs of interpolation roundoff by the contributing sample magnitudes.
            Real distanceScale = queryRadius;
            for (int corner = 0; corner < 8; ++corner)
            {
                const Real weight = ((corner & 1) ? x : 1 - x) * ((corner & 2) ? y : 1 - y) *
                                    ((corner & 4) ? z : 1 - z);
                distanceScale += weight * abs(cornerDistances[corner]);
            }
            const Real tangencyTolerance = k_trilinearRoundoff * distanceScale;
            if (overlap < -tangencyTolerance)
            {
                normal = Vec3::zero();
                overlap = 0;
                return false;
            }
            if (overlap <= tangencyTolerance)
            {
                overlap = 0;
            }

            const Real dx0 = interpolateDistance(
                cornerDistances[1] - cornerDistances[0], cornerDistances[3] - cornerDistances[2], y);
            const Real dx1 = interpolateDistance(
                cornerDistances[5] - cornerDistances[4], cornerDistances[7] - cornerDistances[6], y);
            const Vec3 localGradient = inverseGridSpacing * Vec3{
                interpolateDistance(dx0, dx1, z),
                interpolateDistance(edge10 - edge00, edge11 - edge01, z),
                face1 - face0};
            normal = rotateUnit(levelSetOrientation, localGradient);
            if (!tryNormalize(normal))
            {
                normal = Vec3::zero();
                overlap = 0;
                return false;
            }
            return true;
        }
    } // namespace detail

    /// Detects a sphere against the sampled slave level set and projects its center onto the slave surface.
    /// Supply the cell and eight distances [m] for the sphere center. A miss clears all outputs.
    /// @param[out] point World projection of the sphere center onto the slave surface [m].
    /// @param[out] normal Unit outward normal of the slave field in world coordinates.
    /// @param[out] overlap Sphere penetration depth [m].
    FUNDEM_MATH_HD inline bool detectSphereLevelSetContact(
        Vec3& point,
        Vec3& normal,
        Real& overlap,
        const Vec3& spherePosition,
        const Quaternion& levelSetOrientation,
        const Vec3& cellFraction,
        const Real (&cornerDistances)[8],
        Real inverseGridSpacing,
        Real sphereRadius) noexcept
    {
        if (!detail::sampleLevelSetContact(
            normal, overlap,
            levelSetOrientation, cellFraction, cornerDistances,
            inverseGridSpacing, sphereRadius))
        {
            point = Vec3::zero();
            return false;
        }
        point = spherePosition - (sphereRadius - overlap) * normal;
        return true;
    }

    /// Detects a master surface node against the sampled slave level set. The point bisects the penetration segment.
    /// Supply the cell and eight distances [m] for the node's world position. A miss clears all outputs.
    /// @param[out] point World midpoint of the node penetration segment [m].
    /// @param[out] normal Unit outward normal of the slave field in world coordinates.
    /// @param[out] overlap Node penetration depth [m].
    FUNDEM_MATH_HD inline bool detectLevelSetNodeContact(
        Vec3& point,
        Vec3& normal,
        Real& overlap,
        const Vec3& nodePosition,
        const Quaternion& levelSetOrientation,
        const Vec3& cellFraction,
        const Real (&cornerDistances)[8],
        Real inverseGridSpacing) noexcept
    {
        if (!detail::sampleLevelSetContact(
            normal, overlap,
            levelSetOrientation, cellFraction, cornerDistances,
            inverseGridSpacing, 0))
        {
            point = Vec3::zero();
            return false;
        }
        point = nodePosition + (0.5 * overlap) * normal;
        return true;
    }
} // namespace fundem
