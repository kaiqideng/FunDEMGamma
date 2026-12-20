/// @file contactSearchKernel.h
#pragma once

#include "geometry/storage/GeometryStorage.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "spatialGrid/storage/SpatialGridStorage.h"

#include <cuda/std/array>

namespace fundem
{
    class SphereRelatedVerletStorage;

    /// Checks all enabled Verlet layers with one host readback. Zero skins disable their respective checks.
    /// The solver refreshes shared spatial grids only for direct searches or invalid candidate tables.
    void launchCheckContactVerletNeighbors(
        SphereRelatedVerletStorage& sphereSphereVerletNeighbors,
        SphereRelatedVerletStorage& sphereLevelSetVerletNeighbors,
        LevelSetInteractionStorage& levelSetInteractions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        Real sphereSphereVerletSkin,
        Real sphereLevelSetVerletSkin,
        Real levelSetParticleVerletSkin,
        Real surfaceNodeVerletSkin,
        cudaStream_t stream);

    /// Finds each sphere pair once. Supply a spatial cell mapping updated from the current device positions.
    /// After topology changes, call build(spheres) and upload(stream) on the batch.
    /// Capture history after the force update on the same stream.
    /// @param[in,out] interactions Device ranges, histories and contact rows of this batch.
    /// @param stream Stream ordering search, the count read and the contact fill.
    /// @return Active contact count on the host. The fill may still be running on stream.
    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereSpatialGrid,
        cudaStream_t stream);

    /// Finds GPU sphere pairs using their closest periodic images.
    /// @param domainLength Domain lengths [m].
    /// @param periodicAxes Periodic axes in x, y, z order.
    /// @param stream Stream ordering count, scan and fill.
    /// @return Active contact count on the host.
    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream);

    /// Finds current sphere contacts, rebuilding the buffered candidates when their reference budget is exhausted.
    /// @param[in,out] interactions Current exact contacts, ranges, and contact histories.
    /// @param[in,out] verletNeighbors Buffered candidates and reference sphere centers.
    /// @param[in,out] sphereSpatialGrid Sphere spatial grid. With a positive skin, refresh on rebuild only.
    /// @param spheres Current device sphere rows.
    /// @param domainLength Domain lengths [m].
    /// @param periodicAxes Periodic axes in x, y, z order.
    /// @param particleVerletSkin Positive buffer or zero for the current spatial grid [m].
    /// @param stream Stream ordering the searches, reference updates, count read, and contact fill.
    /// @return Active contact count on the host. Contact fill may still run on stream.
    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        SpatialGridStorage& sphereSpatialGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        cudaStream_t stream);

    /// Solver entry after cache checks and any required spatial grid updates. Rebuilds only invalid tables.
    /// @param assembleForcesImmediately The following force pass overwrites force and energy outputs before use.
    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        bool assembleForcesImmediately,
        cudaStream_t stream);

    /// Finds sphere-to-level-set contacts with the sphere as master, using the level-set particle spatial grid.
    /// @param[in,out] interactions Device ranges, histories and contact rows of this batch.
    /// @param stream Stream ordering search, the count read and the contact fill.
    /// @return Active contact count on the host. The fill may still be running on stream.
    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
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
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream);

    /// Checks cached sphere and level-set centers on stream and invalidates mixed candidates if their skin is spent.
    /// @param[in,out] verletNeighbors Mixed candidates and independent sphere and level-set reference positions.
    /// @param particleVerletSkin Extra candidate reach [m].
    /// @param stream Displacements use the current device centers. The host decision is ready on return.
    void launchCheckSphereLevelSetVerletNeighbors(
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        Real particleVerletSkin,
        cudaStream_t stream);

    /// Samples mixed contacts after the displacement check. Update the spatial grid for direct searches and rebuilds.
    /// @param[in,out] interactions Current sphere-level-set contacts and previous histories.
    /// @param[in,out] verletNeighbors Mixed candidates, rebuilt with current centers if invalid.
    /// @param particleVerletSkin Extra candidate reach, or zero for direct spatial grid searches [m].
    /// @param stream Stream ordering candidate construction, exact contact counting and fill.
    /// @return Active contact count on the host. The contact fill may still run on stream.
    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        cudaStream_t stream);

    /// Solver entry after cache checks and any required spatial grid updates. Rebuilds only invalid tables.
    /// @param assembleForcesImmediately The following force pass overwrites force and energy outputs before use.
    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        bool assembleForcesImmediately,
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
        const SpatialGridStorage& levelSetParticleSpatialGrid,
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
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        cudaStream_t stream);

    /// Checks both reference poses and invalidates expired caches before the shared spatial grid mapping is updated.
    /// @param[in,out] interactions Particle and node candidate validity after the displacement reduction.
    /// @param particleVerletSkin Positive particle buffer [m].
    /// @param surfaceNodeVerletSkin Node buffer, or zero when only particle pairs are cached [m].
    /// @param stream Stream supplying current poses. The host decision is ready on return.
    void launchCheckLevelSetParticleVerletNeighbors(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin,
        cudaStream_t stream);

    /// Searches using previously checked candidate tables, rebuilding only the invalid layers on stream.
    /// Supply a current particle mapping for a direct search or particle rebuild.
    /// @param[in,out] interactions Current node contacts, candidate tables and previous histories.
    /// @param particleVerletSkin Particle buffer, or zero for a direct search [m].
    /// @param surfaceNodeVerletSkin Node buffer, or zero for all master nodes [m].
    /// @return Active contact count on the host. The contact fill may still run on stream.
    /// @param assembleForcesImmediately The following force pass overwrites force and energy outputs before use.
    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin,
        bool assembleForcesImmediately,
        cudaStream_t stream);

    /// Finds current contacts using cached LevelSetParticle neighbors and optional surface-node neighbors.
    /// Invalidate both candidate caches before changing the skins or spatial grid topology.
    /// @param particleVerletSkin Positive expansion of the particle pair search [m].
    /// @param surfaceNodeVerletSkin Expansion of the surface-node search, or zero for body-only caching [m].
    /// @param stream Stream ordering reference updates, the count read and the contact fill.
    /// @return Active contact count on the host. Contact fill may still be enqueued on stream.
    int launchSearchLevelSetParticleVerletContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin,
        cudaStream_t stream);
} // namespace fundem
