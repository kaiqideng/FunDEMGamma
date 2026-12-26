/// @file GeometryStorage.cpp
#include "GeometryStorage.h"

#include "geometry/types/GeometryInput.h"
#include "geometry/types/LevelSetVerletEnvelope.h"
#include "math/Constants.h"
#include "math/FixedArray.h"
#include "math/Vec3.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace fundem
{
#if FUNDEMGAMMA_HAS_CUDA
    void GeometryStorage::upload(cudaStream_t stream)
    {
        uploadForContactSearch(stream);
        surfaceTriangles_.upload(stream);
    }

    void GeometryStorage::uploadForContactSearch(cudaStream_t stream)
    {
        geometries_.upload(stream);
        signedDistances_.upload(stream);
        sdfCellContactFlags_.upload(stream);
        surfaceNodes_.upload(stream);
    }
#endif

    namespace
    {
        constexpr std::size_t k_maxElementCount = std::numeric_limits<int>::max();
        constexpr Real k_envelopeRoundoff = 32 * std::numeric_limits<Real>::epsilon();

        /// Adds the current and incoming record counts within the supported 32-bit index range.
        /// @throws std::length_error if the combined count exceeds the supported range.
        std::size_t computeCombinedCount(std::size_t storedCount, std::size_t addedCount)
        {
            if (addedCount > k_maxElementCount - storedCount)
            {
                throw std::length_error("Geometry table exceeds the int index range.");
            }
            return storedCount + addedCount;
        }

        /// Multiplies the validated axis counts to obtain the number of grid samples.
        /// @throws std::length_error if the sample count exceeds the supported index range.
        std::size_t computeSdfGridNodeCount(const FixedArray<int, 3>& sdfGridNodeCountsPerAxis)
        {
            std::size_t sdfGridNodeCount = 1;
            for (const int axisSdfNodeCount : sdfGridNodeCountsPerAxis)
            {
                // GeometryStorage::add calls LevelSetGeometry::isValid first, requiring at least two nodes per axis.
                if (sdfGridNodeCount > k_maxElementCount / static_cast<std::size_t>(axisSdfNodeCount))
                {
                    throw std::length_error("Geometry grid exceeds the int index range.");
                }
                sdfGridNodeCount *= static_cast<std::size_t>(axisSdfNodeCount);
            }
            return sdfGridNodeCount;
        }

        /// Bounds both surface nodes and interpolated signed-distance hits about the geometry origin [m].
        /// @param input Validated shape SDF grid and signed-distance samples.
        /// @param surfaceNodeBoundingRadius Distance from the local origin to the farthest surface node [m].
        Real computeSearchBoundingRadius(const GeometryInput& input, Real surfaceNodeBoundingRadius)
        {
            const auto& sdfGridNodeCountsPerAxis = input.gridNodeCountsPerAxis();
            const Vec3& sdfGridOrigin = input.gridOrigin();
            const Real sdfGridSpacing = input.gridSpacing();
            const auto& signedDistanceSamples = input.signedDistances();
            Real sdfGridBoundingRadius = 0;
            Real maximumRadiusMinusDistance = std::numeric_limits<Real>::lowest();
            std::size_t sdfGridNodeIndex = 0;
            for (int z = 0; z < sdfGridNodeCountsPerAxis[2]; ++z)
            {
                for (int y = 0; y < sdfGridNodeCountsPerAxis[1]; ++y)
                {
                    for (int x = 0; x < sdfGridNodeCountsPerAxis[0]; ++x)
                    {
                        const Vec3 sdfGridNodePosition{sdfGridOrigin.x + x * sdfGridSpacing,
                                                       sdfGridOrigin.y + y * sdfGridSpacing,
                                                       sdfGridOrigin.z + z * sdfGridSpacing};
                        const Real sdfGridNodeRadius = norm(sdfGridNodePosition);
                        sdfGridBoundingRadius = std::max(sdfGridBoundingRadius, sdfGridNodeRadius);
                        maximumRadiusMinusDistance =
                            std::max(maximumRadiusMinusDistance,
                                     sdfGridNodeRadius - signedDistanceSamples[sdfGridNodeIndex]);
                        ++sdfGridNodeIndex;
                    }
                }
            }

            // Position and signed distance use the same trilinear weights. Convexity gives
            // |p| - phi(p) <= max_i(|p_i| - phi_i), so a hit with phi(p) <= r has |p| <= that bound + r.
            // The farthest SDF grid corner also bounds every position in the sampled domain.
            constexpr Real k_roundoffAllowance = 16 * std::numeric_limits<Real>::epsilon();
            // Cover roundoff in both the node positions and the radius minus distance.
            const Real sdfSearchRadius = std::min(
                sdfGridBoundingRadius, maximumRadiusMinusDistance) + k_roundoffAllowance * sdfGridBoundingRadius;
            const Real searchRadius = std::max(
                sdfSearchRadius, surfaceNodeBoundingRadius + k_roundoffAllowance * surfaceNodeBoundingRadius);
            return searchRadius > 0 ? std::nextafter(searchRadius, std::numeric_limits<Real>::infinity()) : 0;
        }

        /// Tests the eight SDF samples of one interpolation cell against the query threshold.
        bool canPackedSdfCellContainContact(const Real* sdfSamples,
                                            std::size_t sdfGridRowStride,
                                            std::size_t sdfGridPlaneStride,
                                            Real contactThreshold) noexcept
        {
            const Real sdfCellCornerDistances[8]{sdfSamples[0],
                                                 sdfSamples[1],
                                                 sdfSamples[sdfGridRowStride],
                                                 sdfSamples[sdfGridRowStride + 1],
                                                 sdfSamples[sdfGridPlaneStride],
                                                 sdfSamples[sdfGridPlaneStride + 1],
                                                 sdfSamples[sdfGridPlaneStride + sdfGridRowStride],
                                                 sdfSamples[sdfGridPlaneStride + sdfGridRowStride + 1]};
            return canSdfCellContainContact(sdfCellCornerDistances, contactThreshold);
        }

        /// Bounds the complete rotational sweep of cells that can meet the contact threshold.
        /// @param geometry Validated signed-distance grid metadata.
        /// @param signedDistances Contiguous signed-distance samples for the geometry.
        /// @param axis Enabled geometry-local sweep axis.
        /// @param contactThreshold Maximum distance for a possible contact [m].
        /// @return Closed radial and axial bounds, or an empty interval when none can be represented.
        FixedArray<Real, 4> computeVerletEnvelopeBounds(
            const LevelSetGeometry& geometry,
            const Real* signedDistances,
            LevelSetVerletEnvelopeAxis axis,
            Real contactThreshold)
        {
            const int axialIndex = static_cast<int>(axis);
            const int firstRadialIndex = (axialIndex + 1) % 3;
            const int secondRadialIndex = (axialIndex + 2) % 3;
            const auto& sdfGridNodeCountsPerAxis = geometry.gridNodeCountsPerAxis();
            const auto& sdfGridOrigin = geometry.gridOrigin();
            const Real sdfGridSpacing = geometry.gridSpacing();
            const auto sdfGridRowStride = static_cast<std::size_t>(sdfGridNodeCountsPerAxis[0]);
            const auto sdfGridPlaneStride = sdfGridRowStride * static_cast<std::size_t>(sdfGridNodeCountsPerAxis[1]);
            const Real infinity = std::numeric_limits<Real>::infinity();
            Real radialMinimum = infinity;
            Real radialMaximum = 0;
            Real axialMinimum = infinity;
            Real axialMaximum = -infinity;

            for (int z = 0; z < sdfGridNodeCountsPerAxis[2] - 1; ++z)
            {
                for (int y = 0; y < sdfGridNodeCountsPerAxis[1] - 1; ++y)
                {
                    for (int x = 0; x < sdfGridNodeCountsPerAxis[0] - 1; ++x)
                    {
                        const std::size_t sdfCellCornerIndex = static_cast<std::size_t>(z) * sdfGridPlaneStride +
                            static_cast<std::size_t>(y) * sdfGridRowStride + static_cast<std::size_t>(x);
                        if (!canPackedSdfCellContainContact(signedDistances + sdfCellCornerIndex,
                                                            sdfGridRowStride,
                                                            sdfGridPlaneStride,
                                                            contactThreshold))
                        {
                            continue;
                        }

                        const Vec3 sdfCellMinimum{std::fma(x, sdfGridSpacing, sdfGridOrigin.x),
                                                  std::fma(y, sdfGridSpacing, sdfGridOrigin.y),
                                                  std::fma(z, sdfGridSpacing, sdfGridOrigin.z)};
                        const Vec3 sdfCellMaximum{std::fma(x + 1, sdfGridSpacing, sdfGridOrigin.x),
                                                  std::fma(y + 1, sdfGridSpacing, sdfGridOrigin.y),
                                                  std::fma(z + 1, sdfGridSpacing, sdfGridOrigin.z)};

                        // Each transverse interval contributes zero minimum distance if it crosses the axis.
                        const Real firstRadialMinimum =
                            std::max({Real{0}, sdfCellMinimum[firstRadialIndex], -sdfCellMaximum[firstRadialIndex]});
                        const Real secondRadialMinimum =
                            std::max({Real{0}, sdfCellMinimum[secondRadialIndex], -sdfCellMaximum[secondRadialIndex]});
                        const Real firstRadialMaximum = std::max(
                            std::abs(sdfCellMinimum[firstRadialIndex]), std::abs(sdfCellMaximum[firstRadialIndex]));
                        const Real secondRadialMaximum = std::max(
                            std::abs(sdfCellMinimum[secondRadialIndex]), std::abs(sdfCellMaximum[secondRadialIndex]));

                        radialMinimum = std::min(radialMinimum, std::hypot(firstRadialMinimum, secondRadialMinimum));
                        radialMaximum = std::max(radialMaximum, std::hypot(firstRadialMaximum, secondRadialMaximum));
                        axialMinimum = std::min(axialMinimum, sdfCellMinimum[axialIndex]);
                        axialMaximum = std::max(axialMaximum, sdfCellMaximum[axialIndex]);
                    }
                }
            }
            if (radialMinimum == infinity)
            {
                return k_emptyLevelSetVerletEnvelopeBounds;
            }

            // Round the full SDF cell bounds outward, including coordinate and radius arithmetic.
            const Real roundoff = k_envelopeRoundoff * geometry.gridBoundingRadius();
            const FixedArray<Real, 4> verletEnvelopeBounds{
                std::max(Real{0}, std::nextafter(radialMinimum - roundoff, -infinity)),
                std::nextafter(radialMaximum + roundoff, infinity),
                std::nextafter(axialMinimum - roundoff, -infinity),
                std::nextafter(axialMaximum + roundoff, infinity)};
            if (!isFinite(verletEnvelopeBounds[1]) || !isFinite(verletEnvelopeBounds[2]) ||
                !isFinite(verletEnvelopeBounds[3]))
            {
                return k_emptyLevelSetVerletEnvelopeBounds;
            }
            return verletEnvelopeBounds;
        }

        /// Builds the zero-threshold envelope used by level-set surface nodes.
        /// @param[in,out] geometry Validated SDF geometry. Leaves an unrepresentable envelope disabled.
        /// @param input Validated signed-distance grid and sweep axis.
        void buildVerletEnvelope(LevelSetGeometry& geometry, const GeometryInput& input)
        {
            const LevelSetVerletEnvelopeAxis axis = input.verletEnvelopeAxis();
            if (axis == LevelSetVerletEnvelopeAxis::None)
            {
                return;
            }
            const auto verletEnvelopeBounds =
                computeVerletEnvelopeBounds(geometry, input.signedDistances().data(), axis, 0);
            if (verletEnvelopeBounds[0] > verletEnvelopeBounds[1])
            {
                return;
            }

            const Real maximumAxialDistance =
                std::max(std::abs(verletEnvelopeBounds[2]), std::abs(verletEnvelopeBounds[3]));
            const Real envelopeBoundingRadius = std::nextafter(
                (1 + k_envelopeRoundoff) * std::hypot(verletEnvelopeBounds[1], maximumAxialDistance),
                std::numeric_limits<Real>::infinity());
            if (isFinite(envelopeBoundingRadius))
            {
                geometry.setVerletEnvelope(verletEnvelopeBounds, axis, envelopeBoundingRadius);
            }
        }

        /// Appends the source records in order after the destination capacity is reserved.
        /// @tparam t_record Shape record type that can be copied without throwing.
        /// @param[in,out] storage Destination packed table with capacity for the appended rows.
        /// @param records Shape-local records to append.
        template <class t_record>
        void appendRecords(HostDeviceStorage<t_record>& storage, const std::vector<t_record>& records)
        {
            static_assert(std::is_nothrow_copy_constructible_v<t_record>);
            for (const t_record& record : records)
            {
                storage.add(record);
            }
        }

        using OffsetGetter = int (LevelSetGeometry::*)() const noexcept;

        /// Computes the number of packed records for a shape from its offset and the next boundary.
        std::size_t computeElementCount(
            const HostDeviceStorage<LevelSetGeometry>& geometries,
            std::size_t geometryIndex,
            OffsetGetter getOffset,
            std::size_t totalElementCount)
        {
            const std::size_t beginOffset = (geometries.host(geometryIndex).*getOffset)();
            const std::size_t endOffset = geometryIndex + 1 < geometries.size()
                ? static_cast<std::size_t>((geometries.host(geometryIndex + 1).*getOffset)()) : totalElementCount;
            return endOffset - beginOffset;
        }

        /// Converts a checked shape-local index to an index in the packed table.
        /// @throws std::out_of_range if the local index is outside the selected shape.
        std::size_t
        computeStorageIndex(std::size_t beginOffset, std::size_t elementCount, std::size_t localElementIndex)
        {
            if (localElementIndex >= elementCount)
            {
                throw std::out_of_range("Local index is outside this geometry.");
            }
            return beginOffset + localElementIndex;
        }
    } // namespace

    const LevelSetGeometry& GeometryStorage::geometry(std::size_t geometryIndex) const
    {
        return geometries_.host(geometryIndex);
    }

    const Real& GeometryStorage::signedDistance(std::size_t geometryIndex, std::size_t localSdfGridNodeIndex) const
    {
        const std::size_t signedDistanceOffset = geometry(geometryIndex).signedDistanceOffset();
        return signedDistances_.host(
            computeStorageIndex(signedDistanceOffset, signedDistanceCount(geometryIndex), localSdfGridNodeIndex));
    }

    const SurfaceNode& GeometryStorage::surfaceNode(std::size_t geometryIndex, std::size_t localSurfaceNodeIndex) const
    {
        const std::size_t surfaceNodeOffset = geometry(geometryIndex).surfaceNodeOffset();
        return surfaceNodes_.host(
            computeStorageIndex(surfaceNodeOffset, surfaceNodeCount(geometryIndex), localSurfaceNodeIndex));
    }

    const SurfaceTriangle& GeometryStorage::surfaceTriangle(std::size_t geometryIndex,
                                                            std::size_t localSurfaceTriangleIndex) const
    {
        const std::size_t surfaceTriangleOffset = geometry(geometryIndex).surfaceTriangleOffset();
        return surfaceTriangles_.host(
            computeStorageIndex(surfaceTriangleOffset, surfaceTriangleCount(geometryIndex), localSurfaceTriangleIndex));
    }

    const Real* GeometryStorage::signedDistanceData(std::size_t geometryIndex) const
    {
        return &signedDistances_.host(geometry(geometryIndex).signedDistanceOffset());
    }

    const unsigned char* GeometryStorage::sdfCellContactFlagData(std::size_t geometryIndex) const
    {
        return &sdfCellContactFlags_.host(geometry(geometryIndex).signedDistanceOffset());
    }

    int GeometryStorage::add(const GeometryInput& input)
    {
        const auto& signedDistances = input.signedDistances();
        const auto& surfaceNodes = input.surfaceNodes();
        const auto& surfaceTriangles = input.surfaceTriangles();
        const std::size_t totalGeometryCount = computeCombinedCount(geometries_.size(), 1);
        const std::size_t totalSignedDistanceCount =
            computeCombinedCount(signedDistances_.size(), signedDistances.size());
        const std::size_t totalSurfaceNodeCount = computeCombinedCount(surfaceNodes_.size(), surfaceNodes.size());
        const std::size_t totalSurfaceTriangleCount =
            computeCombinedCount(surfaceTriangles_.size(), surfaceTriangles.size());

        if (!isFinite(input.gridSpacing()) || input.gridSpacing() <= 0)
        {
            throw std::invalid_argument("Geometry grid spacing must be finite and positive.");
        }
        if (!isValidLevelSetVerletEnvelopeAxis(input.verletEnvelopeAxis()))
        {
            throw std::invalid_argument("The level-set geometry requires a valid Verlet envelope axis.");
        }
        LevelSetGeometry storedGeometry;
        storedGeometry.setGrid(input.gridOrigin(), input.gridNodeCountsPerAxis(), input.gridSpacing());
        storedGeometry.setVolume(input.volume());
        storedGeometry.setUnitDensityInertiaTensor(input.unitDensityInertiaTensor());
        if (!storedGeometry.isValid())
        {
            throw std::invalid_argument("Invalid level-set geometry metadata.");
        }
        storedGeometry.setSignedDistanceOffset(static_cast<int>(signedDistances_.size()));
        storedGeometry.setSurfaceNodeOffset(static_cast<int>(surfaceNodes_.size()));
        storedGeometry.setSurfaceTriangleOffset(static_cast<int>(surfaceTriangles_.size()));
        if (signedDistances.size() != computeSdfGridNodeCount(storedGeometry.gridNodeCountsPerAxis()))
        {
            throw std::invalid_argument("Expected one signed distance per grid node.");
        }
        for (const Real signedDistance : signedDistances)
        {
            if (!isFinite(signedDistance))
            {
                throw std::invalid_argument("Invalid signed distance in geometry.");
            }
        }
        Real surfaceNodeBoundingRadius = 0;
        for (const SurfaceNode& surfaceNode : surfaceNodes)
        {
            if (!surfaceNode.isValid())
            {
                throw std::invalid_argument("Invalid surface node in geometry.");
            }
            surfaceNodeBoundingRadius = std::max(surfaceNodeBoundingRadius, norm(surfaceNode.localPosition()));
        }
        storedGeometry.setBoundingRadius(surfaceNodeBoundingRadius);
        storedGeometry.setSearchBoundingRadius(computeSearchBoundingRadius(input, surfaceNodeBoundingRadius));
        buildVerletEnvelope(storedGeometry, input);
        for (const SurfaceTriangle& triangle : surfaceTriangles)
        {
            if (!triangle.isValid())
            {
                throw std::invalid_argument("Invalid triangle in geometry.");
            }
            for (const int localSurfaceNodeIndex : triangle.nodeIndices())
            {
                if (static_cast<std::size_t>(localSurfaceNodeIndex) >= surfaceNodes.size())
                {
                    throw std::invalid_argument("Triangle references a node outside this geometry.");
                }
            }
        }

        // Allocate before appending. Flags and samples share a stride and offset, including unused upper faces.
        geometries_.reserveHost(totalGeometryCount);
        signedDistances_.reserveHost(totalSignedDistanceCount);
        sdfCellContactFlags_.reserveHost(totalSignedDistanceCount);
        surfaceNodes_.reserveHost(totalSurfaceNodeCount);
        surfaceTriangles_.reserveHost(totalSurfaceTriangleCount);
        const auto& sdfGridNodeCountsPerAxis = storedGeometry.gridNodeCountsPerAxis();
        const std::size_t sdfGridRowStride = sdfGridNodeCountsPerAxis[0];
        const std::size_t sdfGridPlaneStride = sdfGridRowStride * sdfGridNodeCountsPerAxis[1];
        const auto signedDistanceOffset = signedDistances_.size();
        sdfCellContactFlags_.resizeHost(totalSignedDistanceCount);
        for (int z = 0; z < sdfGridNodeCountsPerAxis[2] - 1; ++z)
        {
            for (int y = 0; y < sdfGridNodeCountsPerAxis[1] - 1; ++y)
            {
                const std::size_t sdfGridRowOffset = z * sdfGridPlaneStride + y * sdfGridRowStride;
                for (int x = 0; x < sdfGridNodeCountsPerAxis[0] - 1; ++x)
                {
                    const std::size_t sdfCellCornerIndex = sdfGridRowOffset + x;
                    sdfCellContactFlags_.host(signedDistanceOffset + sdfCellCornerIndex) =
                        canPackedSdfCellContainContact(
                            signedDistances.data() + sdfCellCornerIndex, sdfGridRowStride, sdfGridPlaneStride, 0);
                }
            }
        }
        appendRecords(signedDistances_, signedDistances);
        appendRecords(surfaceNodes_, surfaceNodes);
        appendRecords(surfaceTriangles_, surfaceTriangles);
        static_assert(std::is_nothrow_copy_constructible_v<LevelSetGeometry>);
        return static_cast<int>(geometries_.add(storedGeometry));
    }

    void GeometryStorage::buildSphereContactEnvelopes(Real maximumSphereRadius)
    {
        if (!isFinite(maximumSphereRadius) || maximumSphereRadius < 0)
        {
            throw std::invalid_argument("The maximum sphere contact envelope radius must be finite and nonnegative.");
        }
        // Validate all shapes before replacing any envelope. Pure level-set models need no sphere clearance.
        for (std::size_t geometryIndex = 0; maximumSphereRadius > 0 && geometryIndex < size(); ++geometryIndex)
        {
            const auto& sdfGridNodeCountsPerAxis = geometries_.host(geometryIndex).gridNodeCountsPerAxis();
            const auto* signedDistances = signedDistanceData(geometryIndex);
            const int sdfRowStride = sdfGridNodeCountsPerAxis[0];
            const int sdfPlaneStride = sdfRowStride * sdfGridNodeCountsPerAxis[1];
            const int lastSdfNodeX = sdfGridNodeCountsPerAxis[0] - 1;
            const int lastSdfNodeY = sdfGridNodeCountsPerAxis[1] - 1;
            const int lastSdfNodeZ = sdfGridNodeCountsPerAxis[2] - 1;
            Real minimumPositiveBoundaryDistance = std::numeric_limits<Real>::infinity();
            const auto includeSdfBoundarySample = [&](int sdfNodeIndex)
            {
                const Real boundarySignedDistance = signedDistances[sdfNodeIndex];
                if (boundarySignedDistance > 0)
                {
                    minimumPositiveBoundaryDistance = std::min(minimumPositiveBoundaryDistance, boundarySignedDistance);
                }
            };

            for (int z = 0; z <= lastSdfNodeZ; ++z)
            {
                for (int y = 0; y <= lastSdfNodeY; ++y)
                {
                    const int firstSdfNodeIndex = z * sdfPlaneStride + y * sdfRowStride;
                    if (z == 0 || z == lastSdfNodeZ || y == 0 || y == lastSdfNodeY)
                    {
                        for (int x = 0; x <= lastSdfNodeX; ++x)
                        {
                            includeSdfBoundarySample(firstSdfNodeIndex + x);
                        }
                    }
                    else
                    {
                        includeSdfBoundarySample(firstSdfNodeIndex);
                        includeSdfBoundarySample(firstSdfNodeIndex + lastSdfNodeX);
                    }
                }
            }

            if (maximumSphereRadius >= minimumPositiveBoundaryDistance)
            {
                throw std::invalid_argument(
                    "Maximum sphere radius must be less than every positive grid boundary signed distance for "
                    "level-set geometry " + std::to_string(geometryIndex) + " (radius " +
                    std::to_string(maximumSphereRadius) + " m, minimum positive boundary distance " +
                    std::to_string(minimumPositiveBoundaryDistance) + " m).");
            }
        }

        for (std::size_t geometryIndex = 0; geometryIndex < geometries_.size(); ++geometryIndex)
        {
            auto& geometry = geometries_.host(geometryIndex);
            const auto axis = geometry.verletEnvelopeAxis();
            const auto sphereContactEnvelopeBounds = maximumSphereRadius > 0 && axis != LevelSetVerletEnvelopeAxis::None
                ? computeVerletEnvelopeBounds(geometry, signedDistanceData(geometryIndex), axis, maximumSphereRadius)
                : k_emptyLevelSetVerletEnvelopeBounds;
            geometry.setSphereContactEnvelopeBounds(sphereContactEnvelopeBounds);
        }
    }

    void GeometryStorage::swapRowsHost(GeometryStorage& other) noexcept
    {
        const auto exchange = [](auto& first, auto& second)
        {
            using Row = std::decay_t<decltype(first.host(0))>;
            std::vector<Row> rows;
            first.swapRowsHost(rows);
            second.swapRowsHost(rows);
            first.swapRowsHost(rows);
        };
        exchange(geometries_, other.geometries_);
        exchange(signedDistances_, other.signedDistances_);
        exchange(sdfCellContactFlags_, other.sdfCellContactFlags_);
        exchange(surfaceNodes_, other.surfaceNodes_);
        exchange(surfaceTriangles_, other.surfaceTriangles_);
    }

    std::size_t GeometryStorage::size() const
    {
        return geometries_.size();
    }

    std::size_t GeometryStorage::signedDistanceCount(std::size_t geometryIndex) const
    {
        return computeElementCount(
            geometries_, geometryIndex, &LevelSetGeometry::signedDistanceOffset, signedDistances_.size());
    }

    std::size_t GeometryStorage::surfaceNodeCount(std::size_t geometryIndex) const
    {
        return computeElementCount(
            geometries_, geometryIndex, &LevelSetGeometry::surfaceNodeOffset, surfaceNodes_.size());
    }

    std::size_t GeometryStorage::surfaceTriangleCount(std::size_t geometryIndex) const
    {
        return computeElementCount(
            geometries_, geometryIndex, &LevelSetGeometry::surfaceTriangleOffset, surfaceTriangles_.size());
    }

#if FUNDEMGAMMA_HAS_CUDA
    GeometryStorage::DeviceView GeometryStorage::device() const
    {
        auto view = contactSearchDevice();
        if (surfaceTriangles_.deviceRowCount() != 0)
        {
            view.surfaceTriangles_ = surfaceTriangles_.readOnlyDevice();
        }
        return view;
    }

    GeometryStorage::DeviceView GeometryStorage::contactSearchDevice() const
    {
        return {geometries_.readOnlyDevice(), signedDistances_.device(), surfaceNodes_.readOnlyDevice(),
                {}, sdfCellContactFlags_.device().data_};
    }
#endif
} // namespace fundem
