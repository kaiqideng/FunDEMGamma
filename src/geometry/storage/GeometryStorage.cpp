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
#include <type_traits>
#include <vector>

namespace fundem
{
#if FUNDEMGAMMA_HAS_CUDA
    void GeometryStorage::upload(cudaStream_t stream)
    {
        geometries_.upload(stream);
        signedDistances_.upload(stream);
        surfaceNodes_.upload(stream);
        surfaceTriangles_.upload(stream);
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
        std::size_t computeGridNodeCount(const FixedArray<int, 3>& gridNodeCountsPerAxis)
        {
            std::size_t sampleCount = 1;
            for (const int axisNodeCount : gridNodeCountsPerAxis)
            {
                // GeometryStorage::add calls LevelSetGeometry::isValid first, requiring at least two nodes per axis.
                if (sampleCount > k_maxElementCount / static_cast<std::size_t>(axisNodeCount))
                {
                    throw std::length_error("Geometry grid exceeds the int index range.");
                }
                sampleCount *= static_cast<std::size_t>(axisNodeCount);
            }
            return sampleCount;
        }

        /// Bounds both surface nodes and interpolated signed-distance hits about the geometry origin [m].
        /// @param input Validated shape grid and signed-distance samples.
        /// @param surfaceNodeRadius Distance from the local origin to the farthest surface node [m].
        Real computeSearchBoundingRadius(const GeometryInput& input, Real surfaceNodeRadius)
        {
            const auto& counts = input.gridNodeCountsPerAxis();
            const Vec3& origin = input.gridOrigin();
            const Real spacing = input.gridSpacing();
            const auto& signedDistanceSamples = input.signedDistances();
            Real gridRadius = 0;
            Real maximumRadiusMinusDistance = std::numeric_limits<Real>::lowest();
            std::size_t sampleIndex = 0;
            for (int z = 0; z < counts[2]; ++z)
            {
                for (int y = 0; y < counts[1]; ++y)
                {
                    for (int x = 0; x < counts[0]; ++x)
                    {
                        const Vec3 position{origin.x + x * spacing, origin.y + y * spacing, origin.z + z * spacing};
                        const Real radius = norm(position);
                        gridRadius = std::max(gridRadius, radius);
                        maximumRadiusMinusDistance = std::max(
                            maximumRadiusMinusDistance, radius - signedDistanceSamples[sampleIndex].value());
                        ++sampleIndex;
                    }
                }
            }

            // Position and signed distance use the same trilinear weights. Convexity gives
            // |p| - phi(p) <= max_i(|p_i| - phi_i), so a hit with phi(p) <= r has |p| <= that bound + r.
            // The farthest grid corner also bounds every position in the sampled domain.
            constexpr Real k_roundoffAllowance = 16 * std::numeric_limits<Real>::epsilon();
            // The grid radius covers both the origin and the nodes, including roundoff in node positions and radius minus distance.
            const Real fieldRadius = std::min(gridRadius, maximumRadiusMinusDistance) + k_roundoffAllowance * gridRadius;
            const Real searchRadius = std::max(fieldRadius, surfaceNodeRadius + k_roundoffAllowance * surfaceNodeRadius);
            return searchRadius > 0 ? std::nextafter(searchRadius, std::numeric_limits<Real>::infinity()) : 0;
        }

        /// Bounds the complete rotational sweep of cells that can meet the contact threshold.
        /// @param geometry Validated signed-distance grid metadata.
        /// @param signedDistances Contiguous signed-distance samples for the geometry.
        /// @param axis Enabled geometry-local sweep axis.
        /// @param contactThreshold Maximum distance for a possible contact [m].
        /// @return Closed radial and axial bounds, or an empty interval when none can be represented.
        FixedArray<Real, 4> computeVerletEnvelopeBounds(
            const LevelSetGeometry& geometry,
            const SignedDistance* signedDistances,
            LevelSetVerletEnvelopeAxis axis,
            Real contactThreshold)
        {
            const int axialIndex = static_cast<int>(axis);
            const int firstRadialIndex = (axialIndex + 1) % 3;
            const int secondRadialIndex = (axialIndex + 2) % 3;
            const auto& counts = geometry.gridNodeCountsPerAxis();
            const auto& origin = geometry.gridOrigin();
            const Real spacing = geometry.gridSpacing();
            const auto rowStride = static_cast<std::size_t>(counts[0]);
            const auto planeStride = rowStride * static_cast<std::size_t>(counts[1]);
            const Real infinity = std::numeric_limits<Real>::infinity();
            Real radialMinimum = infinity;
            Real radialMaximum = 0;
            Real axialMinimum = infinity;
            Real axialMaximum = -infinity;

            for (int z = 0; z < counts[2] - 1; ++z)
            {
                for (int y = 0; y < counts[1] - 1; ++y)
                {
                    for (int x = 0; x < counts[0] - 1; ++x)
                    {
                        const std::size_t firstCorner = static_cast<std::size_t>(z) * planeStride +
                            static_cast<std::size_t>(y) * rowStride + static_cast<std::size_t>(x);
                        Real cornerDistances[8];
                        for (int corner = 0; corner < 8; ++corner)
                        {
                            const std::size_t sampleIndex = firstCorner + (corner & 1) +
                                ((corner & 2) != 0 ? rowStride : 0) + ((corner & 4) != 0 ? planeStride : 0);
                            cornerDistances[corner] = signedDistances[sampleIndex].value();
                        }
                        if (!canLevelSetParticleContactCellContainContact(cornerDistances, contactThreshold))
                        {
                            continue;
                        }

                        const Vec3 lower{std::fma(x, spacing, origin.x),
                                         std::fma(y, spacing, origin.y),
                                         std::fma(z, spacing, origin.z)};
                        const Vec3 upper{std::fma(x + 1, spacing, origin.x),
                                         std::fma(y + 1, spacing, origin.y),
                                         std::fma(z + 1, spacing, origin.z)};

                        // Each transverse interval contributes zero minimum distance if it crosses the axis.
                        const Real firstRadialMinimum =
                            std::max({Real{0}, lower[firstRadialIndex], -upper[firstRadialIndex]});
                        const Real secondRadialMinimum =
                            std::max({Real{0}, lower[secondRadialIndex], -upper[secondRadialIndex]});
                        const Real firstRadialMaximum = std::max(
                            std::abs(lower[firstRadialIndex]), std::abs(upper[firstRadialIndex]));
                        const Real secondRadialMaximum = std::max(
                            std::abs(lower[secondRadialIndex]), std::abs(upper[secondRadialIndex]));

                        radialMinimum = std::min(radialMinimum, std::hypot(firstRadialMinimum, secondRadialMinimum));
                        radialMaximum = std::max(radialMaximum, std::hypot(firstRadialMaximum, secondRadialMaximum));
                        axialMinimum = std::min(axialMinimum, lower[axialIndex]);
                        axialMaximum = std::max(axialMaximum, upper[axialIndex]);
                    }
                }
            }
            if (radialMinimum == infinity)
            {
                return k_emptyLevelSetVerletEnvelopeBounds;
            }

            // Round the complete cell bounds outward, including coordinate and radius arithmetic.
            const Real roundoff = k_envelopeRoundoff * geometry.gridBoundingRadius();
            const FixedArray<Real, 4> bounds{
                std::max(Real{0}, std::nextafter(radialMinimum - roundoff, -infinity)),
                std::nextafter(radialMaximum + roundoff, infinity),
                std::nextafter(axialMinimum - roundoff, -infinity),
                std::nextafter(axialMaximum + roundoff, infinity)};
            if (!isFinite(bounds[1]) || !isFinite(bounds[2]) || !isFinite(bounds[3]))
            {
                return k_emptyLevelSetVerletEnvelopeBounds;
            }
            return bounds;
        }

        /// Builds the zero-threshold envelope used by LevelSet surface nodes.
        /// @param[in,out] geometry Validated grid metadata. Leaves the envelope disabled if none can be represented.
        /// @param input Validated signed-distance grid and sweep axis.
        void buildVerletEnvelope(LevelSetGeometry& geometry, const GeometryInput& input)
        {
            const LevelSetVerletEnvelopeAxis axis = input.verletEnvelopeAxis();
            if (axis == LevelSetVerletEnvelopeAxis::None)
            {
                return;
            }
            const auto bounds = computeVerletEnvelopeBounds(geometry, input.signedDistances().data(), axis, 0);
            if (bounds[0] > bounds[1])
            {
                return;
            }

            const Real maximumAxialDistance = std::max(std::abs(bounds[2]), std::abs(bounds[3]));
            const Real radius = std::nextafter(
                (1 + k_envelopeRoundoff) * std::hypot(bounds[1], maximumAxialDistance),
                std::numeric_limits<Real>::infinity());
            if (isFinite(radius))
            {
                geometry.setVerletEnvelope(bounds, axis, radius);
            }
        }

        /// Checks every input record before insertion.
        /// @tparam t_record Input record type exposing isValid().
        /// @param records Shape-local records to validate.
        /// @param errorMessage Message for the first invalid record.
        /// @throws std::invalid_argument if any record is invalid.
        template <class t_record>
        void requireValidRecords(const std::vector<t_record>& records, const char* errorMessage)
        {
            for (const t_record& record : records)
            {
                if (!record.isValid())
                {
                    throw std::invalid_argument(errorMessage);
                }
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
            OffsetGetter offset,
            std::size_t totalElementCount)
        {
            const std::size_t begin = (geometries.host(geometryIndex).*offset)();
            const std::size_t end = geometryIndex + 1 < geometries.size()
                ? static_cast<std::size_t>((geometries.host(geometryIndex + 1).*offset)()) : totalElementCount;
            return end - begin;
        }

        /// Converts a checked shape-local index to an index in the packed table.
        /// @throws std::out_of_range if the local index is outside the selected shape.
        std::size_t computeStorageIndex(std::size_t beginOffset, std::size_t count, std::size_t localIndex)
        {
            if (localIndex >= count)
            {
                throw std::out_of_range("Local index is outside this geometry.");
            }
            return beginOffset + localIndex;
        }
    } // namespace

    const LevelSetGeometry& GeometryStorage::geometry(std::size_t geometryIndex) const
    {
        return geometries_.host(geometryIndex);
    }

    const SignedDistance& GeometryStorage::signedDistance(std::size_t geometryIndex, std::size_t localIndex) const
    {
        const std::size_t beginOffset = geometry(geometryIndex).signedDistanceOffset();
        return signedDistances_.host(computeStorageIndex(beginOffset, signedDistanceCount(geometryIndex), localIndex));
    }

    const SurfaceNode& GeometryStorage::surfaceNode(std::size_t geometryIndex, std::size_t localIndex) const
    {
        const std::size_t beginOffset = geometry(geometryIndex).surfaceNodeOffset();
        return surfaceNodes_.host(computeStorageIndex(beginOffset, surfaceNodeCount(geometryIndex), localIndex));
    }

    const SurfaceTriangle& GeometryStorage::surfaceTriangle(std::size_t geometryIndex, std::size_t localIndex) const
    {
        const std::size_t beginOffset = geometry(geometryIndex).surfaceTriangleOffset();
        return surfaceTriangles_.host(
            computeStorageIndex(beginOffset, surfaceTriangleCount(geometryIndex), localIndex));
    }

    const SignedDistance* GeometryStorage::signedDistanceData(std::size_t geometryIndex) const
    {
        return &signedDistances_.host(geometry(geometryIndex).signedDistanceOffset());
    }

    int GeometryStorage::add(const GeometryInput& input)
    {
        const auto& signedDistances = input.signedDistances();
        const auto& surfaceNodes = input.surfaceNodes();
        const auto& surfaceTriangles = input.surfaceTriangles();
        const std::size_t geometryCount = computeCombinedCount(geometries_.size(), 1);
        const std::size_t distanceCount = computeCombinedCount(signedDistances_.size(), signedDistances.size());
        const std::size_t nodeCount = computeCombinedCount(surfaceNodes_.size(), surfaceNodes.size());
        const std::size_t triangleCount = computeCombinedCount(surfaceTriangles_.size(), surfaceTriangles.size());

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
        if (signedDistances.size() != computeGridNodeCount(storedGeometry.gridNodeCountsPerAxis()))
        {
            throw std::invalid_argument("Expected one signed distance per grid node.");
        }
        requireValidRecords(signedDistances, "Invalid signed distance in geometry.");
        Real boundingRadius = 0;
        for (const SurfaceNode& node : surfaceNodes)
        {
            if (!node.isValid())
            {
                throw std::invalid_argument("Invalid surface node in geometry.");
            }
            boundingRadius = std::max(boundingRadius, norm(node.localPosition()));
        }
        storedGeometry.setBoundingRadius(boundingRadius);
        storedGeometry.setSearchBoundingRadius(computeSearchBoundingRadius(input, boundingRadius));
        buildVerletEnvelope(storedGeometry, input);
        requireValidRecords(surfaceTriangles, "Invalid triangle in geometry.");
        for (const SurfaceTriangle& triangle : surfaceTriangles)
        {
            for (const int localNodeIndex : triangle.nodeIndices())
            {
                if (static_cast<std::size_t>(localNodeIndex) >= surfaceNodes.size())
                {
                    throw std::invalid_argument("Triangle references a node outside this geometry.");
                }
            }
        }

        // Reserve all four arrays before committing any rows so an allocation failure preserves the collection.
        geometries_.reserveHost(geometryCount);
        signedDistances_.reserveHost(distanceCount);
        surfaceNodes_.reserveHost(nodeCount);
        surfaceTriangles_.reserveHost(triangleCount);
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
        for (std::size_t geometryIndex = 0; geometryIndex < geometries_.size(); ++geometryIndex)
        {
            auto& geometry = geometries_.host(geometryIndex);
            const auto axis = geometry.verletEnvelopeAxis();
            const auto bounds = maximumSphereRadius > 0 && axis != LevelSetVerletEnvelopeAxis::None
                ? computeVerletEnvelopeBounds(geometry, signedDistanceData(geometryIndex), axis, maximumSphereRadius)
                : k_emptyLevelSetVerletEnvelopeBounds;
            geometry.setSphereContactEnvelopeBounds(bounds);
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
        return {geometries_.readOnlyDevice(), signedDistances_.readOnlyDevice(),
                surfaceNodes_.readOnlyDevice(), surfaceTriangles_.readOnlyDevice()};
    }
#endif
} // namespace fundem
