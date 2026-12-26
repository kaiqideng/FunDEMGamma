/// @file GeometryStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "geometry/types/GeometryInput.h"
#include "geometry/types/LevelSetGeometry.h"
#include "geometry/types/SurfaceNode.h"
#include "geometry/types/SurfaceTriangle.h"

#if FUNDEMGAMMA_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstddef>

namespace fundem
{
    /// Owns shared level-set shapes and their packed grid and surface data in insertion order.
    class GeometryStorage
    {
    public:
#if FUNDEMGAMMA_HAS_CUDA
        /// Read-only field arrays on one GPU, borrowed until the next append, upload or destruction.
        class DeviceView
        {
        public:
            HostDeviceStorage<LevelSetGeometry>::ConstDeviceView geometries_;
            HostDeviceStorage<Real>::ConstDeviceView signedDistances_;
            HostDeviceStorage<SurfaceNode>::ConstDeviceView surfaceNodes_;
            HostDeviceStorage<SurfaceTriangle>::ConstDeviceView surfaceTriangles_;
            const unsigned char* sdfCellContactFlags_{}; ///< Indexed by the lower corner of each SDF cell.
        };

        // CUDA stream operations
        /// Uploads complete geometry including surface connectivity.
        /// @param stream Stream on the GPU that owns the device tables.
        void upload(cudaStream_t stream);

        /// Uploads only the geometry, samples, cell flags and nodes required by contact search.
        /// @param stream Stream on the GPU that owns the device tables.
        void uploadForContactSearch(cudaStream_t stream);
#endif

        // Host geometry
        /// Borrows a shape record until the next insertion. An invalid index throws std::out_of_range.
        const LevelSetGeometry& geometry(std::size_t geometryIndex) const;
        /// Borrows a shape sample by its local SDF grid index until the next insertion.
        /// @throws std::out_of_range if the geometry or sample index is missing.
        const Real& signedDistance(std::size_t geometryIndex, std::size_t localSdfGridNodeIndex) const;
        /// Borrows a shape node by its local surface index until the next insertion.
        /// @throws std::out_of_range if the geometry or node index is missing.
        const SurfaceNode& surfaceNode(std::size_t geometryIndex, std::size_t localSurfaceNodeIndex) const;
        /// Borrows a shape triangle by its local surface index until the next insertion.
        /// @throws std::out_of_range if the geometry or triangle index is missing.
        const SurfaceTriangle& surfaceTriangle(std::size_t geometryIndex, std::size_t localSurfaceTriangleIndex) const;

        /// Borrows the contiguous host samples for one geometry until the next insertion.
        /// Use local indices from findSdfInterpolationCell to read the eight interpolation corners.
        const Real* signedDistanceData(std::size_t geometryIndex) const;

        /// Borrows the candidate flags at the same local offsets as the signed-distance samples.
        const unsigned char* sdfCellContactFlagData(std::size_t geometryIndex) const;

        /// Appends one shape, deriving its bounding radius and three packed array offsets.
        /// @param input Shape mass properties, SDF grid and surface data.
        /// @return Stable geometry index used by level-set particles.
        /// @throws std::invalid_argument for invalid metadata, data or connectivity.
        /// @throws std::length_error if any packed table or grid exceeds the supported int count.
        int add(const GeometryInput& input);

        /// Rebuilds configured swept sphere-center bounds from the stored signed-distance grids.
        /// Call before uploading geometry to the GPU. Pass zero to clear all sphere-center bounds.
        /// @param maximumSphereRadius Maximum radius of the spheres that can contact the opted-in shapes [m].
        void buildSphereContactEnvelopes(Real maximumSphereRadius);

        /// Exchanges validated host geometry tables before a full device upload.
        void swapRowsHost(GeometryStorage& other) noexcept;

        /// Returns the number of stored geometries.
        std::size_t size() const;

        /// Returns the signed-distance sample count for the selected geometry.
        std::size_t signedDistanceCount(std::size_t geometryIndex) const;
        /// Returns the surface node count for the selected geometry.
        std::size_t surfaceNodeCount(std::size_t geometryIndex) const;
        /// Returns the surface triangle count for the selected geometry.
        std::size_t surfaceTriangleCount(std::size_t geometryIndex) const;

#if FUNDEMGAMMA_HAS_CUDA
        /// Borrows all uploaded tables. Connectivity is empty until uploaded with upload().
        DeviceView device() const;
        /// Borrows the tables used for contact search, leaving triangle connectivity empty.
        DeviceView contactSearchDevice() const;
#endif

    private:
        HostDeviceStorage<LevelSetGeometry> geometries_;     ///< Metadata indexed by level-set particles.
        HostDeviceStorage<Real> signedDistances_;  ///< SDF samples packed in shape order [m].
        HostDeviceStorage<SurfaceNode> surfaceNodes_;        ///< Sampling points in each shape's local frame.
        HostDeviceStorage<SurfaceTriangle> surfaceTriangles_; ///< Connectivity local to each shape.
        HostDeviceStorage<unsigned char> sdfCellContactFlags_; ///< One for candidate cells, zero for unused rows.
    };
} // namespace fundem
