/// @file contactSearchKernel.h
#pragma once

#include "geometry/storage/GeometryStorage.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "spatialGrid/storage/SpatialGridStorage.h"

#include <cuda/std/array>

namespace fundem
{
    /// Finds each sphere pair once. Supply a cell mapping updated from the current device positions.
    /// After topology changes, call build(spheres) and upload(stream) on the batch.
    /// Capture history after the force update on the same stream.
    /// @param[in,out] interactions Device ranges, histories and contact rows of this batch.
    /// @param stream Stream ordering search, the count read and the contact fill.
    /// @return Active contact count on the host. The fill may still be running on stream.
    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereGrid,
        cudaStream_t stream);

    /// Finds GPU sphere pairs using their closest periodic images.
    /// @param domainLength Domain lengths [m].
    /// @param periodicAxes Periodic axes in x, y, z order.
    /// @param stream Stream ordering count, scan and fill.
    /// @return Active contact count on the host.
    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream);

    /// Finds sphere-to-level-set contacts with the sphere as master, using the current level-set grid.
    /// @param[in,out] interactions Device ranges, histories and contact rows of this batch.
    /// @param stream Stream ordering search, the count read and the contact fill.
    /// @return Active contact count on the host. The fill may still be running on stream.
    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        cudaStream_t stream);

    /// Samples GPU sphere centers against their closest periodic level-set images.
    /// @param domainLength Domain lengths [m].
    /// @param periodicAxes Periodic axes in x, y, z order.
    /// @param stream Stream ordering count, scan and fill.
    /// @return Active contact count on the host.
    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream);

    /// Builds particle candidates and nodal contacts on the owning GPU.
    /// After topology changes, call build(levelSetParticles, geometries) and upload(stream) on the batch.
    /// @param[in,out] interactions Device ranges, histories, candidates and contacts of this batch.
    /// @param stream Stream ordering candidate and node-contact searches and their count reads.
    /// @return Active nodal contact count on the host. The contact fill may still be running on stream.
    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        cudaStream_t stream);

    /// Builds GPU level-set particle candidates and nodal contacts using their closest periodic images.
    /// @param domainLength Domain lengths [m].
    /// @param periodicAxes Periodic axes in x, y, z order.
    /// @param stream Stream ordering count, scan and fill.
    /// @return Active contact count on the host.
    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream);
} // namespace fundem
