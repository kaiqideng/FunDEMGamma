/// @file sphereSphereContactSearch.cpp
#include "contactSearchInternal.h"

#include "execution/cpu/updateParticleGridCellMapping.h"

#include <cmath>

namespace fundem
{
    namespace
    {
        /// Visits each grid candidate owned by a mobile master using the physical pair ordering.
        /// @tparam t_visitCandidate Callable receiving the owned slave index, sphere and position.
        template <class t_visitCandidate>
        void visitOwnedSphereCandidates(
            const SphereStorage& spheres,
            const SpatialGridStorage& sphereSpatialGrid,
            const Sphere& masterSphere,
            const std::array<int, SpatialGridStorage::k_maximumGridLevelCount>& spatialCellRowEndsByGridLevel,
            const t_visitCandidate& visitCandidate,
            int masterParticleIndex,
            Real masterSearchRadius,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes)
        {
            if (masterSphere.inverseMass() == 0)
            {
                return;
            }
            const int firstSpatialGridLevelIndex =
                findFirstSpatialGridLevelIndex(sphereSpatialGrid, masterSphere.radius());
            detail::visitContactCandidates(
                sphereSpatialGrid, spheres, masterSphere.position(), spatialCellRowEndsByGridLevel,
                [&](int slaveParticleIndex, const Sphere& slaveSphere, const Vec3& slavePosition)
                {
                    if (isContactPairOwner(
                            masterParticleIndex, slaveParticleIndex, masterSphere.radius(),
                            slaveSphere.radius(), slaveSphere.inverseMass()))
                    {
                        visitCandidate(slaveParticleIndex, slaveSphere, slavePosition);
                    }
                },
                masterSearchRadius, firstSpatialGridLevelIndex, domainLength, periodicAxes);
        }

        /// Evaluates one sphere pair at the supplied image and appends an active contact.
        /// @param[in,out] blockContacts Contact rows already collected by the search block.
        void appendDetectedSphereSphereContact(
            std::vector<SphereRelatedContact>& blockContacts,
            const SphereRelatedInteractionStorage& interactions,
            const Sphere& masterSphere,
            const Sphere& slaveSphere,
            const Vec3& slavePosition,
            int masterParticleIndex,
            int slaveParticleIndex)
        {
            Vec3 contactPoint, contactNormal;
            Real overlap, effectiveRadius;
            if (detectSphereSphereContact(
                contactPoint, contactNormal, overlap, effectiveRadius,
                masterSphere.position(), slavePosition, masterSphere.radius(), slaveSphere.radius()))
            {
                detail::appendSphereRelatedContact(
                    blockContacts, interactions, contactPoint, contactNormal,
                    masterParticleIndex, slaveParticleIndex, overlap, effectiveRadius,
                    computeEffectiveMass(masterSphere.inverseMass(), slaveSphere.inverseMass()));
            }
        }

        /// Searches the nearby cells for contacts owned by one master sphere.
        /// @param[in,out] blockContacts Contact rows to which the master sphere results are appended.
        void findSphereSphereContacts(
            std::vector<SphereRelatedContact>& blockContacts,
            const SphereRelatedInteractionStorage& interactions,
            const SphereStorage& spheres,
            const SpatialGridStorage& sphereSpatialGrid,
            const std::array<int, SpatialGridStorage::k_maximumGridLevelCount>& spatialCellRowEndsByGridLevel,
            int masterParticleIndex,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes)
        {
            const auto& masterSphere = spheres.host(masterParticleIndex);
            visitOwnedSphereCandidates(
                spheres, sphereSpatialGrid, masterSphere, spatialCellRowEndsByGridLevel,
                [&](int slaveParticleIndex, const Sphere& slaveSphere, const Vec3& slavePosition)
                {
                    appendDetectedSphereSphereContact(
                        blockContacts, interactions, masterSphere, slaveSphere, slavePosition,
                        masterParticleIndex, slaveParticleIndex);
                },
                masterParticleIndex, masterSphere.radius(), domainLength, periodicAxes);
        }

        /// Bounds pair approach by the two largest displacements of distinct spheres, including prescribed motion.
        Real launchComputeSphereSphereRelativeDisplacementBound(
            const SphereRelatedVerletStorage& verletNeighbors,
            const SphereStorage& spheres)
        {
            const auto& sphereReferencePositions = verletNeighbors.masterReferencePositions();
            const auto sphereCount = spheres.size();
            Real largestSquaredDisplacement = 0;
            Real secondLargestSquaredDisplacement = 0;
#ifdef _OPENMP
#pragma omp parallel if(sphereCount > 512)
#endif
            {
                Real workerLargestSquaredDisplacement = 0;
                Real workerSecondLargestSquaredDisplacement = 0;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                for (std::size_t sphereIndex = 0; sphereIndex < sphereCount; ++sphereIndex)
                {
                    const Real squaredDisplacement = distanceSquared(
                        spheres.host(sphereIndex).position(), sphereReferencePositions.host(sphereIndex));
                    workerSecondLargestSquaredDisplacement = std::max(
                        workerSecondLargestSquaredDisplacement,
                        std::min(workerLargestSquaredDisplacement, squaredDisplacement));
                    workerLargestSquaredDisplacement = std::max(workerLargestSquaredDisplacement, squaredDisplacement);
                }
                // Merge disjoint worker ranges. Equal maxima from different spheres count twice.
#ifdef _OPENMP
#pragma omp critical(fundemSphereVerletMaxima)
#endif
                {
                    secondLargestSquaredDisplacement = std::max(
                        {secondLargestSquaredDisplacement, workerSecondLargestSquaredDisplacement,
                         std::min(largestSquaredDisplacement, workerLargestSquaredDisplacement)});
                    largestSquaredDisplacement = std::max(largestSquaredDisplacement, workerLargestSquaredDisplacement);
                }
            }
            return std::sqrt(largestSquaredDisplacement) + std::sqrt(secondLargestSquaredDisplacement);
        }

        /// Rebuilds buffered host sphere candidates and snapshots all reference centers.
        /// @param[in,out] verletNeighbors Candidate storage reset for the current sphere count.
        void launchBuildSphereSphereVerletNeighbors(
            SphereRelatedVerletStorage& verletNeighbors,
            const SphereStorage& spheres,
            const SpatialGridStorage& sphereSpatialGrid,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes,
            Real particleVerletSkin)
        {
            const auto spatialCellRowEndsByGridLevel = cellRowEndsByGridLevelHost(sphereSpatialGrid);
            detail::launchBuildSphereVerletNeighbors(
                verletNeighbors, spheres,
                [&](auto& blockNeighbors, const Sphere& masterSphere, int masterParticleIndex)
                {
                    const Real masterSearchRadius = masterSphere.radius() + particleVerletSkin;
                    visitOwnedSphereCandidates(
                        spheres, sphereSpatialGrid, masterSphere, spatialCellRowEndsByGridLevel,
                        [&](int slaveParticleIndex, const Sphere& slaveSphere, const Vec3& slavePosition)
                        {
                            // Distinct coincident spheres remain candidates until their centers separate.
                            if (hasBoundingSphereOverlap(
                                    masterSphere.position(), slavePosition,
                                    masterSearchRadius, slaveSphere.radius()))
                            {
                                blockNeighbors.push_back(slaveParticleIndex);
                            }
                        },
                        masterParticleIndex, masterSearchRadius, domainLength, periodicAxes);
                });
        }
    } // namespace

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereSpatialGrid)
    {
        return launchSearchSphereSphereContacts(
            interactions, spheres, sphereSpatialGrid, {}, {});
    }

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes)
    {
        const bool usesPeriodicAxes = hasPeriodicAxes(periodicAxes);
        const auto spatialCellRowEndsByGridLevel = cellRowEndsByGridLevelHost(sphereSpatialGrid);
        return detail::launchSearchSphereContacts(
            interactions,
            [&](std::vector<SphereRelatedContact>& blockContacts, int masterParticleIndex)
            {
                findSphereSphereContacts(
                    blockContacts, interactions,
                    spheres, sphereSpatialGrid, spatialCellRowEndsByGridLevel,
                    masterParticleIndex,
                    usesPeriodicAxes ? &domainLength : nullptr, usesPeriodicAxes ? &periodicAxes : nullptr);
            },
            spheres.size());
    }

    void launchCheckSphereSphereVerletNeighbors(
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        Real particleVerletSkin)
    {
        if (verletNeighbors.hasValidNeighbors() &&
            launchComputeSphereSphereRelativeDisplacementBound(verletNeighbors, spheres) >= particleVerletSkin)
        {
            verletNeighbors.invalidateNeighbors();
        }
    }

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real particleVerletSkin)
    {
        if (particleVerletSkin == 0)
        {
            return launchSearchSphereSphereContacts(
                interactions, spheres, sphereSpatialGrid, domainLength, periodicAxes);
        }
        if (!verletNeighbors.hasValidNeighbors())
        {
            const bool usesPeriodicAxes = hasPeriodicAxes(periodicAxes);
            launchBuildSphereSphereVerletNeighbors(
                verletNeighbors, spheres, sphereSpatialGrid,
                usesPeriodicAxes ? &domainLength : nullptr,
                usesPeriodicAxes ? &periodicAxes : nullptr, particleVerletSkin);
        }
        return detail::launchDetectSphereVerletContacts(
            interactions, verletNeighbors, spheres, spheres,
            sphereSpatialGrid.minimumBoundary(), domainLength, periodicAxes,
            [&](auto& blockContacts, const Sphere& masterSphere, const Sphere& slaveSphere,
                const Vec3& slavePosition, int masterParticleIndex, int slaveParticleIndex)
            {
                appendDetectedSphereSphereContact(
                    blockContacts, interactions, masterSphere, slaveSphere, slavePosition,
                    masterParticleIndex, slaveParticleIndex);
            });
    }

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereRelatedVerletStorage& verletNeighbors,
        SpatialGridStorage& sphereSpatialGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real particleVerletSkin)
    {
        if (particleVerletSkin > 0)
        {
            launchCheckSphereSphereVerletNeighbors(verletNeighbors, spheres, particleVerletSkin);
            if (!verletNeighbors.hasValidNeighbors())
            {
                if (hasPeriodicAxes(periodicAxes))
                {
                    launchUpdateParticleGridCellMapping(sphereSpatialGrid, spheres, domainLength, periodicAxes);
                }
                else
                {
                    launchUpdateParticleGridCellMapping(sphereSpatialGrid, spheres);
                }
            }
        }
        return launchSearchSphereSphereContacts(
            interactions, verletNeighbors, spheres, sphereSpatialGrid, domainLength, periodicAxes, particleVerletSkin);
    }
} // namespace fundem
