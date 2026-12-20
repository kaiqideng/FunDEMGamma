/// @file sphereLevelSetContactSearch.cpp
#include "contactSearchInternal.h"

#include <cmath>

namespace fundem
{
    namespace
    {
        /// Samples a candidate using its current pose and restores the previous spring on a hit.
        void appendDetectedSphereLevelSetContact(
            std::vector<SphereRelatedContact>& blockContacts,
            const SphereRelatedInteractionStorage& interactions,
            const GeometryStorage& geometries,
            const Sphere& masterSphere,
            const LevelSetParticle& slaveParticle,
            const Vec3& slavePosition,
            int masterParticleIndex,
            int slaveParticleIndex)
        {
            const Real slaveInverseMass = slaveParticle.inverseMass();
            const auto& slaveGeometry = geometries.geometry(slaveParticle.geometryIndex());
            Vec3 nearestSdfGridNodeOffset, contactPoint, contactNormal;
            Real sdfCornerSignedDistances[8], overlap;
            if (detail::sampleSlaveSdfCell(
                nearestSdfGridNodeOffset, sdfCornerSignedDistances,
                masterSphere.position(), slavePosition,
                slaveParticle.orientation(), slaveGeometry,
                [&]
                {
                    return geometries.signedDistanceData(slaveParticle.geometryIndex());
                },
                masterSphere.radius(), slaveInverseMass == 0) &&
                detectSphereLevelSetContact(
                    contactPoint, contactNormal, overlap,
                    masterSphere.position(), slaveParticle.orientation(),
                    nearestSdfGridNodeOffset, sdfCornerSignedDistances,
                    slaveGeometry.inverseGridSpacing(), masterSphere.radius()))
            {
                detail::appendSphereRelatedContact(
                    blockContacts, interactions,
                    contactPoint, contactNormal,
                    masterParticleIndex, slaveParticleIndex,
                    overlap, masterSphere.radius(),
                    computeEffectiveMass(masterSphere.inverseMass(), slaveInverseMass));
            }
        }

        /// Samples candidate level-set fields near one sphere and appends its detected contacts.
        /// @param[in,out] blockContacts Contact rows to which the master sphere results are appended.
        void findSphereLevelSetContacts(
            std::vector<SphereRelatedContact>& blockContacts,
            const SphereRelatedInteractionStorage& interactions,
            const SphereStorage& spheres,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const SpatialGridStorage& levelSetParticleSpatialGrid,
            const std::array<int, SpatialGridStorage::k_maximumGridLevelCount>& spatialCellRowEndsByGridLevel,
            int masterParticleIndex,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes)
        {
            const auto& masterSphere = spheres.host(masterParticleIndex);
            detail::visitContactCandidates(
                levelSetParticleSpatialGrid, levelSetParticles, masterSphere.position(), spatialCellRowEndsByGridLevel,
                [&](int slaveParticleIndex, const LevelSetParticle& slaveParticle, const Vec3& slavePosition)
                {
                    const Real slaveInverseMass = slaveParticle.inverseMass();
                    if (masterSphere.inverseMass() == 0 && slaveInverseMass == 0)
                    {
                        return;
                    }
                    appendDetectedSphereLevelSetContact(
                        blockContacts, interactions, geometries, masterSphere, slaveParticle,
                        slavePosition, masterParticleIndex, slaveParticleIndex);
                },
                masterSphere.radius(), 0, domainLength, periodicAxes);
        }

        /// Builds a pose-independent superset using the full search radius of every slave field.
        /// The buffered spheres remain conservative under arbitrary rotation of the slave.
        void launchBuildSphereLevelSetVerletNeighbors(
            SphereRelatedVerletStorage& verletNeighbors,
            const SphereStorage& spheres,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const SpatialGridStorage& levelSetParticleSpatialGrid,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes,
            Real particleVerletSkin)
        {
            auto& levelSetReferencePositions = verletNeighbors.slaveReferencePositions();
            const auto levelSetParticleCount = levelSetParticles.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(levelSetParticleCount > 512)
#endif
            for (std::size_t slaveParticleIndex = 0; slaveParticleIndex < levelSetParticleCount; ++slaveParticleIndex)
            {
                levelSetReferencePositions.host(slaveParticleIndex) =
                    levelSetParticles.host(slaveParticleIndex).position();
            }

            const auto spatialCellRowEndsByGridLevel = cellRowEndsByGridLevelHost(levelSetParticleSpatialGrid);
            detail::launchBuildSphereVerletNeighbors(
                verletNeighbors, spheres,
                [&](auto& blockNeighbors, const Sphere& masterSphere, int)
                {
                    const Real masterSearchRadius = masterSphere.radius() + particleVerletSkin;
                    detail::visitContactCandidates(
                        levelSetParticleSpatialGrid, levelSetParticles,
                        masterSphere.position(), spatialCellRowEndsByGridLevel,
                        [&](int slaveParticleIndex, const LevelSetParticle& slaveParticle, const Vec3& slavePosition)
                        {
                            if (masterSphere.inverseMass() == 0 && slaveParticle.inverseMass() == 0)
                            {
                                return;
                            }
                            const auto& slaveGeometry = geometries.geometry(slaveParticle.geometryIndex());
                            if (hasBoundingSphereOverlap(
                                    masterSphere.position(), slavePosition,
                                    masterSearchRadius, slaveGeometry.searchBoundingRadius()))
                            {
                                blockNeighbors.push_back(slaveParticleIndex);
                            }
                        },
                        masterSearchRadius, 0, domainLength, periodicAxes);
                });
        }
    } // namespace

    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid)
    {
        return launchSearchSphereLevelSetContacts(
            interactions, spheres, levelSetParticles, geometries, levelSetParticleSpatialGrid, {}, {});
    }

    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes)
    {
        const bool usesPeriodicAxes = hasPeriodicAxes(periodicAxes);
        const auto spatialCellRowEndsByGridLevel = cellRowEndsByGridLevelHost(levelSetParticleSpatialGrid);
        return detail::launchSearchSphereContacts(
            interactions,
            [&](std::vector<SphereRelatedContact>& blockContacts, int masterParticleIndex)
            {
                findSphereLevelSetContacts(
                    blockContacts, interactions,
                    spheres, levelSetParticles,
                    geometries,
                    levelSetParticleSpatialGrid, spatialCellRowEndsByGridLevel,
                    masterParticleIndex,
                    usesPeriodicAxes ? &domainLength : nullptr, usesPeriodicAxes ? &periodicAxes : nullptr);
            },
            spheres.size());
    }

    void launchCheckSphereLevelSetVerletNeighbors(
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        Real particleVerletSkin)
    {
        if (!verletNeighbors.hasValidNeighbors())
        {
            return;
        }

        const auto& sphereReferencePositions = verletNeighbors.masterReferencePositions();
        const auto& levelSetReferencePositions = verletNeighbors.slaveReferencePositions();
        const auto sphereCount = spheres.size();
        const auto levelSetParticleCount = levelSetParticles.size();
        Real maximumSphereCenterDisplacementSquared = 0;
        Real maximumLevelSetCenterDisplacementSquared = 0;
#ifdef _OPENMP
#pragma omp parallel if(sphereCount + levelSetParticleCount > 512) \
    reduction(max : maximumSphereCenterDisplacementSquared, maximumLevelSetCenterDisplacementSquared)
#endif
        {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (std::size_t masterParticleIndex = 0; masterParticleIndex < sphereCount; ++masterParticleIndex)
            {
                maximumSphereCenterDisplacementSquared = std::max(
                    maximumSphereCenterDisplacementSquared,
                    distanceSquared(
                        spheres.host(masterParticleIndex).position(),
                        sphereReferencePositions.host(masterParticleIndex)));
            }
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (std::size_t slaveParticleIndex = 0;
                 slaveParticleIndex < levelSetParticleCount; ++slaveParticleIndex)
            {
                maximumLevelSetCenterDisplacementSquared = std::max(
                    maximumLevelSetCenterDisplacementSquared,
                    distanceSquared(
                        levelSetParticles.host(slaveParticleIndex).position(),
                        levelSetReferencePositions.host(slaveParticleIndex)));
            }
        }
        const Real relativeDisplacementBound = std::sqrt(maximumSphereCenterDisplacementSquared) +
            std::sqrt(maximumLevelSetCenterDisplacementSquared);
        if (relativeDisplacementBound >= particleVerletSkin)
        {
            verletNeighbors.invalidateNeighbors();
        }
    }

    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real particleVerletSkin)
    {
        if (particleVerletSkin == 0)
        {
            return launchSearchSphereLevelSetContacts(
                interactions, spheres, levelSetParticles, geometries, levelSetParticleSpatialGrid,
                domainLength, periodicAxes);
        }
        if (!verletNeighbors.hasValidNeighbors())
        {
            const bool usesPeriodicAxes = hasPeriodicAxes(periodicAxes);
            launchBuildSphereLevelSetVerletNeighbors(
                verletNeighbors, spheres, levelSetParticles, geometries, levelSetParticleSpatialGrid,
                usesPeriodicAxes ? &domainLength : nullptr,
                usesPeriodicAxes ? &periodicAxes : nullptr, particleVerletSkin);
        }
        return detail::launchDetectSphereVerletContacts(
            interactions, verletNeighbors, spheres, levelSetParticles, levelSetParticleSpatialGrid.minimumBoundary(),
            domainLength, periodicAxes,
            [&](auto& blockContacts, const Sphere& masterSphere, const LevelSetParticle& slaveParticle,
                const Vec3& slavePosition, int masterParticleIndex, int slaveParticleIndex)
            {
                appendDetectedSphereLevelSetContact(
                    blockContacts, interactions, geometries, masterSphere, slaveParticle, slavePosition,
                    masterParticleIndex, slaveParticleIndex);
            });
    }
} // namespace fundem
