/// @file levelSetLevelSetContactSearch.cpp
#include "contactSearchInternal.h"

#include "execution/sharedCore/levelSetParticleVerlet.h"
#include "interaction/types/LevelSetContactCandidate.h"

#include <limits>

namespace fundem
{
    namespace
    {
        /// Appends broad-phase neighbors and prepares their shared state for the current master's node queries.
        /// @param[in,out] blockNeighbors Candidate rows collected by the search block.
        /// @param levelSetParticles Read-only level-set particle table.
        /// @param geometries Read-only geometry and signed-distance tables.
        /// @param levelSetParticleSpatialGrid Current spatial grid for level-set particles.
        /// @param domainLength Periodic domain lengths [m].
        /// @param periodicAxes Enabled periodic axes.
        /// @param masterParticleIndex Owner of the candidate rows.
        /// @param[in,out] candidates Scratch rows in candidate order, or null when only collecting the neighbors.
        /// @param particleVerletSkin Extra reach for cached particle candidates [m].
        void findLevelSetParticleNeighbors(
            std::vector<LevelSetParticleNeighbor>& blockNeighbors,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const SpatialGridStorage& levelSetParticleSpatialGrid,
            const Vec3& domainLength,
            const FixedArray<bool, 3>& periodicAxes,
            int masterParticleIndex,
            std::vector<LevelSetContactCandidate>* candidates,
            Real particleVerletSkin = 0)
        {
            const auto& masterParticle = levelSetParticles.host(masterParticleIndex);
            const Vec3& masterPosition = masterParticle.position();
            const Real masterInverseMass = masterParticle.inverseMass();
            const Real masterBoundingRadius = geometries.geometry(masterParticle.geometryIndex()).boundingRadius();
            const Real masterSearchRadius = masterBoundingRadius + particleVerletSkin;
            const int firstSpatialGridLevelIndex =
                findFirstSpatialGridLevelIndex(levelSetParticleSpatialGrid, masterBoundingRadius);
            detail::visitContactCandidates(
                levelSetParticleSpatialGrid, levelSetParticles, masterPosition, domainLength, periodicAxes,
                [&](int slaveParticleIndex, const LevelSetParticle& slaveParticle, const Vec3& slavePosition)
                {
                    const int slaveGeometryIndex = slaveParticle.geometryIndex();
                    const auto& slaveGeometry = geometries.geometry(slaveGeometryIndex);
                    const Real slaveInverseMass = slaveParticle.inverseMass();
                    if (!isContactPairOwner(
                            masterParticleIndex, slaveParticleIndex,
                            masterBoundingRadius, slaveGeometry.boundingRadius(), slaveInverseMass) ||
                        !hasBoundingSphereOverlap(
                            masterPosition, slavePosition, masterSearchRadius, slaveGeometry.searchBoundingRadius()))
                    {
                        return;
                    }
                    const auto envelopeAxis = particleVerletSkin > 0 && slaveInverseMass == 0
                        ? slaveGeometry.verletEnvelopeAxis() : LevelSetVerletEnvelopeAxis::None;
                    const bool overlapsSlaveSearchBounds = envelopeAxis != LevelSetVerletEnvelopeAxis::None
                        ? overlapsLevelSetVerletEnvelope(
                            masterPosition, slavePosition, slaveParticle.orientation(),
                            slaveGeometry.verletEnvelopeBounds(), envelopeAxis,
                            slaveGeometry.verletEnvelopeBoundingRadius(), masterSearchRadius)
                        : overlapsSlaveSdfGridBounds(
                            masterPosition, slavePosition, slaveParticle.orientation(),
                            slaveGeometry.gridOrigin(), slaveGeometry.gridNodeCountsPerAxis(),
                            slaveGeometry.gridSpacing(), masterSearchRadius);
                    if (!overlapsSlaveSearchBounds)
                    {
                        return;
                    }
                    blockNeighbors.emplace_back().setNeighborParticleIndex(slaveParticleIndex);
                    if (candidates != nullptr)
                    {
                        candidates->push_back({
                            slavePosition, &slaveParticle.orientation(), &slaveGeometry,
                            geometries.signedDistanceData(slaveGeometryIndex),
                            computeEffectiveMass(masterInverseMass, slaveInverseMass)});
                    }
                },
                masterSearchRadius, firstSpatialGridLevelIndex);
        }

        /// Samples one node against one candidate and appends a hit with its restored spring.
        /// @param[in,out] blockContacts Current search block results.
        /// @param[in,out] particleNeighbor Particle pair receiving detected and penetrating areas.
        /// @param interactions Previous history for the node.
        /// @param candidate Current slave image and distance field.
        /// @param surfaceNodeWorldPosition Current world node position [m].
        /// @param masterParticleIndex Particle owning the sampled node.
        /// @param globalSurfaceNodeIndex Owner of the preceding contact history.
        /// @param surfaceNodeArea Surface area represented by the node [m²].
        /// @return True when a contact was appended.
        inline bool tryAppendLevelSetNodeContact(
            std::vector<LevelSetContact>& blockContacts,
            LevelSetParticleNeighbor& particleNeighbor,
            const LevelSetInteractionStorage& interactions,
            const LevelSetContactCandidate& candidate,
            const Vec3& surfaceNodeWorldPosition,
            int masterParticleIndex,
            int globalSurfaceNodeIndex,
            Real surfaceNodeArea)
        {
            const auto& slaveGeometry = *candidate.slaveGeometry_;
            const auto& slaveOrientation = *candidate.slaveOrientation_;
            Vec3 nearestSdfGridNodeOffset, contactPoint, contactNormal;
            Real sdfCornerSignedDistances[8], overlap;
            if (!detail::sampleSlaveSdfCell(
                nearestSdfGridNodeOffset, sdfCornerSignedDistances,
                surfaceNodeWorldPosition, candidate.slavePosition_,
                slaveOrientation, slaveGeometry,
                [&]
                {
                    return candidate.signedDistanceSamples_;
                },
                0) ||
                !detectLevelSetNodeContact(
                    contactPoint, contactNormal, overlap,
                    surfaceNodeWorldPosition, slaveOrientation,
                    nearestSdfGridNodeOffset, sdfCornerSignedDistances,
                    slaveGeometry.inverseGridSpacing()))
            {
                return false;
            }
            auto& contact = blockContacts.emplace_back();
            detail::setContactPairAndGeometry(
                contact,
                contactPoint, contactNormal, overlap,
                masterParticleIndex, particleNeighbor.neighborParticleIndex());
            contact.setGlobalSurfaceNodeIndex(globalSurfaceNodeIndex);
            contact.setArea(surfaceNodeArea);
            detail::restoreContactHistory(contact, interactions, globalSurfaceNodeIndex);
            particleNeighbor.setTotalContactArea(particleNeighbor.totalContactArea() + surfaceNodeArea);
            if (overlap > 0)
            {
                particleNeighbor.setTotalPenetratingNodeArea(
                    particleNeighbor.totalPenetratingNodeArea() + surfaceNodeArea);
            }
            return true;
        }

        /// Distributes the pair mass over penetrating nodes only, after all areas for this master are known.
        /// @param[in,out] masterContacts First newly detected contact for this master.
        /// @param candidateIndicesByContact Candidate index for each new contact, in contact row order.
        /// @param masterNeighbors First neighbor for this master in either the direct block or the cached pair table.
        void assignLevelSetNodeEffectiveMasses(
            const std::vector<int>& candidateIndicesByContact,
            const std::vector<LevelSetContactCandidate>& candidates,
            LevelSetContact* masterContacts,
            const LevelSetParticleNeighbor* masterNeighbors)
        {
            for (std::size_t contactIndex = 0; contactIndex < candidateIndicesByContact.size(); ++contactIndex)
            {
                auto& contact = masterContacts[contactIndex];
                const auto candidateIndex = candidateIndicesByContact[contactIndex];
                const Real penetratingNodeArea = contact.overlap() > 0 ? contact.area() : 0;
                contact.setEffectiveMass(computeLevelSetNodeEffectiveMass(
                    candidates[candidateIndex].pairEffectiveMass_, penetratingNodeArea,
                    masterNeighbors[candidateIndex].totalPenetratingNodeArea()));
            }
        }

        /// Tests a master node against all particle candidates or its cached subset.
        /// @param[in,out] blockContacts Detected contacts in this search block.
        /// @param[in,out] candidateIndicesByContact Candidate index for each contact of the current master.
        /// @param interactions Previous history and cached surface-node neighbor rows.
        /// @param candidates Slave states in the current master's neighbor order.
        /// @param masterParticle Owner of the sampled node.
        /// @param surfaceNode Geometry node in the master frame.
        /// @param[in,out] masterNeighbors First neighbor of this master, receiving pair area sums.
        /// @param masterParticleIndex Index of the master particle.
        /// @param globalSurfaceNodeIndex Owner of the contact history.
        /// @param candidateCount Number of candidates for this node.
        /// @param particleNeighborRows Cached neighbor rows for this node, or null for the full master list.
        /// @param firstMasterNeighborRow Starting row of the master in the cached particle neighbor table.
        /// @return Number of contacts detected for this node.
        int detectLevelSetNodeContacts(
            std::vector<LevelSetContact>& blockContacts,
            std::vector<int>& candidateIndicesByContact,
            const LevelSetInteractionStorage& interactions,
            const std::vector<LevelSetContactCandidate>& candidates,
            const LevelSetParticle& masterParticle,
            const SurfaceNode& surfaceNode,
            LevelSetParticleNeighbor* masterNeighbors,
            int masterParticleIndex,
            int globalSurfaceNodeIndex,
            int candidateCount,
            const int* particleNeighborRows = nullptr,
            int firstMasterNeighborRow = 0)
        {
            const Vec3 surfaceNodeWorldPosition =
                masterParticle.position() + rotateUnit(masterParticle.orientation(), surfaceNode.localPosition());
            const auto firstNodeContactRow = blockContacts.size();
            for (int nodeCandidateIndex = 0; nodeCandidateIndex < candidateCount; ++nodeCandidateIndex)
            {
                const int candidateIndex = particleNeighborRows
                    ? particleNeighborRows[nodeCandidateIndex] - firstMasterNeighborRow
                    : nodeCandidateIndex;
                if (tryAppendLevelSetNodeContact(
                        blockContacts, masterNeighbors[candidateIndex], interactions, candidates[candidateIndex],
                        surfaceNodeWorldPosition, masterParticleIndex, globalSurfaceNodeIndex, surfaceNode.area()))
                {
                    candidateIndicesByContact.push_back(candidateIndex);
                }
            }
            return static_cast<int>(blockContacts.size() - firstNodeContactRow);
        }
    } // namespace

    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes)
    {
        interactions.invalidateParticleNeighborCache();
        const auto globalSurfaceNodeCount = interactions.globalSurfaceNodes().size();
        const int levelSetParticleCount = static_cast<int>(levelSetParticles.size());
        const int searchBlockCount = detail::computeSearchBlockCount(levelSetParticleCount);
        auto& contactsByBlock = interactions.contactSearchBlocksHost();
        auto& particleNeighborsByBlock = interactions.particleNeighborSearchBlocksHost();
        detail::resetSearchBlocks(contactsByBlock, searchBlockCount);
        detail::resetSearchBlocks(particleNeighborsByBlock, searchBlockCount);
        std::vector<NeighborRange> particleNeighborRanges(levelSetParticleCount);
        auto& nodeContactRanges = interactions.contactRangeScratchHost();
        nodeContactRanges.assign(globalSurfaceNodeCount, NeighborRange{});

        const auto& globalSurfaceNodeOffsets = interactions.globalSurfaceNodeOffsetsByLevelSetParticle();

        detail::launchSearchBlocks(
            [&](int blockIndex, int firstMasterParticleIndex, int masterParticleEndIndex)
            {
                auto& blockContacts = contactsByBlock[blockIndex];
                auto& blockNeighbors = particleNeighborsByBlock[blockIndex];
                std::vector<LevelSetContactCandidate> candidates;
                std::vector<int> candidateIndicesByContact;
                for (int masterParticleIndex = firstMasterParticleIndex;
                     masterParticleIndex < masterParticleEndIndex; ++masterParticleIndex)
                {
                    const auto& masterParticle = levelSetParticles.host(masterParticleIndex);
                    if (masterParticle.inverseMass() == 0)
                    {
                        continue;
                    }
                    const auto firstMasterNeighborRow = blockNeighbors.size();
                    candidates.clear();
                    findLevelSetParticleNeighbors(
                        blockNeighbors, levelSetParticles, geometries, levelSetParticleSpatialGrid,
                        domainLength, periodicAxes, masterParticleIndex, &candidates);
                    particleNeighborRanges[masterParticleIndex].setCount(
                        static_cast<int>(blockNeighbors.size() - firstMasterNeighborRow));
                    if (firstMasterNeighborRow == blockNeighbors.size())
                    {
                        continue;
                    }

                    const int firstGlobalSurfaceNodeIndex = globalSurfaceNodeOffsets[masterParticleIndex];
                    const int globalSurfaceNodeEndIndex = globalSurfaceNodeOffsets[masterParticleIndex + 1];
                    if (firstGlobalSurfaceNodeIndex == globalSurfaceNodeEndIndex)
                    {
                        continue;
                    }
                    const auto* surfaceNodes = &geometries.surfaceNode(masterParticle.geometryIndex(), 0);
                    auto* masterNeighbors = &blockNeighbors[firstMasterNeighborRow];
                    const auto firstMasterContactRow = blockContacts.size();
                    candidateIndicesByContact.clear();
                    for (int globalSurfaceNodeIndex = firstGlobalSurfaceNodeIndex;
                         globalSurfaceNodeIndex < globalSurfaceNodeEndIndex; ++globalSurfaceNodeIndex)
                    {
                        const auto& surfaceNode = surfaceNodes[globalSurfaceNodeIndex - firstGlobalSurfaceNodeIndex];
                        const int nodeContactCount = detectLevelSetNodeContacts(
                            blockContacts, candidateIndicesByContact, interactions, candidates,
                            masterParticle, surfaceNode, masterNeighbors, masterParticleIndex, globalSurfaceNodeIndex,
                            static_cast<int>(candidates.size()));
                        nodeContactRanges[globalSurfaceNodeIndex].setCount(nodeContactCount);
                    }

                    if (!candidateIndicesByContact.empty())
                    {
                        assignLevelSetNodeEffectiveMasses(
                            candidateIndicesByContact, candidates,
                            &blockContacts[firstMasterContactRow], masterNeighbors);
                    }
                }
            },
            levelSetParticleCount, searchBlockCount);

        NeighborRange::computeEndOffsets(particleNeighborRanges);
        const int totalContactCount = NeighborRange::computeEndOffsets(nodeContactRanges);
        const auto neighborBlockOffsets = detail::computeSearchBlockOffsets(particleNeighborsByBlock);
        const auto contactBlockOffsets = detail::computeSearchBlockOffsets(contactsByBlock);
        auto mergedNeighbors = detail::prepareMergeBuffer(
            interactions.particleNeighbors(), neighborBlockOffsets);
        auto mergedContacts = detail::prepareMergeBuffer(interactions.contacts(), contactBlockOffsets);
        detail::launchPublishSearchBlocks(
            interactions.particleNeighbors(), particleNeighborsByBlock, mergedNeighbors, neighborBlockOffsets);
        detail::launchPublishSearchBlocks(
            interactions.contacts(), contactsByBlock, mergedContacts, contactBlockOffsets);
        interactions.particleNeighborRanges().replaceRowsHost(std::move(particleNeighborRanges));
        interactions.nodeContactRanges().swapRowsHost(nodeContactRanges);
        return totalContactCount;
    }

    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid)
    {
        return launchSearchLevelSetLevelSetContacts(
            interactions, levelSetParticles, geometries, levelSetParticleSpatialGrid, {}, {});
    }

    namespace
    {
        /// Merges disjoint particle groups. Crossing groups excludes self-pairs even on ties.
        inline void mergeLevelSetDisplacements(
            Real& maximumMasterDisplacement,
            Real& maximumSlaveDisplacement,
            Real& maximumPairDisplacement,
            Real otherMasterDisplacement,
            Real otherSlaveDisplacement,
            Real otherPairDisplacement)
        {
            maximumPairDisplacement = mergeLevelSetPairDisplacementBounds(
                maximumMasterDisplacement, maximumSlaveDisplacement, maximumPairDisplacement,
                otherMasterDisplacement, otherSlaveDisplacement, otherPairDisplacement);
            maximumMasterDisplacement = std::max(maximumMasterDisplacement, otherMasterDisplacement);
            maximumSlaveDisplacement = std::max(maximumSlaveDisplacement, otherSlaveDisplacement);
        }

        /// Returns a bound on relative motion between distinct particles since the cache was built.
        Real launchComputeLevelSetRelativeDisplacementBound(
            const HostDeviceStorage<LevelSetParticleVerletReferencePose>& referencePoses,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            bool includeMasterRotation)
        {
            constexpr Real k_noDisplacementCandidate = -std::numeric_limits<Real>::infinity();
            Real maximumMasterDisplacement = k_noDisplacementCandidate;
            Real maximumSlaveDisplacement = k_noDisplacementCandidate;
            Real maximumPairDisplacement = 0;
            const auto particleCount = levelSetParticles.size();
#ifdef _OPENMP
#pragma omp parallel if(particleCount > 512)
#endif
            {
                Real workerMaximumMasterDisplacement = k_noDisplacementCandidate;
                Real workerMaximumSlaveDisplacement = k_noDisplacementCandidate;
                Real workerMaximumPairDisplacement = 0;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                for (std::size_t particleIndex = 0; particleIndex < particleCount; ++particleIndex)
                {
                    const auto& particle = levelSetParticles.host(particleIndex);
                    const auto& geometry = geometries.geometry(particle.geometryIndex());
                    const auto& referencePose = referencePoses.host(particleIndex);
                    const bool canOwnContact = particle.inverseMass() != 0;
                    const auto envelopeAxis = canOwnContact
                        ? LevelSetVerletEnvelopeAxis::None : geometry.verletEnvelopeAxis();
                    const Real slaveDisplacement = envelopeAxis != LevelSetVerletEnvelopeAxis::None
                        ? computeLevelSetParticleVerletEnvelopeDisplacement(
                            particle.position(), referencePose.position_,
                            particle.orientation(), referencePose.orientation_,
                            envelopeAxis, geometry.verletEnvelopeBoundingRadius())
                        : computeLevelSetParticleVerletPointDisplacement(
                            particle.position(), referencePose.position_,
                            particle.orientation(), referencePose.orientation_,
                            geometry.gridBoundingRadius());
                    Real masterDisplacement = k_noDisplacementCandidate;
                    if (canOwnContact)
                    {
                        masterDisplacement = includeMasterRotation
                            ? computeLevelSetParticleVerletPointDisplacement(
                                particle.position(), referencePose.position_,
                                particle.orientation(), referencePose.orientation_,
                                geometry.boundingRadius())
                            : distance(particle.position(), referencePose.position_);
                    }
                    mergeLevelSetDisplacements(
                        workerMaximumMasterDisplacement, workerMaximumSlaveDisplacement, workerMaximumPairDisplacement,
                        masterDisplacement, slaveDisplacement, 0);
                }
#ifdef _OPENMP
#pragma omp critical(fundemLevelSetDisplacementBounds)
#endif
                {
                    mergeLevelSetDisplacements(
                        maximumMasterDisplacement, maximumSlaveDisplacement, maximumPairDisplacement,
                        workerMaximumMasterDisplacement, workerMaximumSlaveDisplacement, workerMaximumPairDisplacement);
                }
            }
            return maximumPairDisplacement;
        }

        /// Saves the current poses for the cache that was just built.
        void launchWriteLevelSetParticleVerletReferencePoses(
            HostDeviceStorage<LevelSetParticleVerletReferencePose>& referencePoses,
            const LevelSetParticleStorage& levelSetParticles)
        {
            const auto particleCount = levelSetParticles.size();
            referencePoses.resizeHost(particleCount);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(particleCount > 512)
#endif
            for (std::size_t particleIndex = 0; particleIndex < particleCount; ++particleIndex)
            {
                const auto& particle = levelSetParticles.host(particleIndex);
                auto& referencePose = referencePoses.host(particleIndex);
                referencePose.position_ = particle.position();
                referencePose.orientation_ = particle.orientation();
            }
        }

        /// Publishes buffered LevelSetParticle pairs in original master-row order.
        void launchBuildLevelSetParticleNeighbors(
            LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const SpatialGridStorage& levelSetParticleSpatialGrid,
            const Vec3& domainLength,
            const FixedArray<bool, 3>& periodicAxes,
            Real particleVerletSkin)
        {
            interactions.invalidateParticleNeighborCache();
            const int particleCount = static_cast<int>(levelSetParticles.size());
            const int searchBlockCount = detail::computeSearchBlockCount(particleCount);
            auto& neighborsByBlock = interactions.particleNeighborSearchBlocksHost();
            detail::resetSearchBlocks(neighborsByBlock, searchBlockCount);
            std::vector<NeighborRange> particleNeighborRanges(particleCount);
            detail::launchSearchBlocks(
                [&](int blockIndex, int firstMasterParticleIndex, int masterParticleEndIndex)
                {
                    auto& blockNeighbors = neighborsByBlock[blockIndex];
                    for (int masterParticleIndex = firstMasterParticleIndex;
                         masterParticleIndex < masterParticleEndIndex; ++masterParticleIndex)
                    {
                        if (levelSetParticles.host(masterParticleIndex).inverseMass() == 0)
                        {
                            continue;
                        }
                        const auto firstMasterNeighborRow = blockNeighbors.size();
                        findLevelSetParticleNeighbors(
                            blockNeighbors, levelSetParticles, geometries, levelSetParticleSpatialGrid,
                            domainLength, periodicAxes, masterParticleIndex, nullptr, particleVerletSkin);
                        particleNeighborRanges[masterParticleIndex].setCount(
                            static_cast<int>(blockNeighbors.size() - firstMasterNeighborRow));
                    }
                },
                particleCount, searchBlockCount);

            NeighborRange::computeEndOffsets(particleNeighborRanges);
            const auto neighborBlockOffsets = detail::computeSearchBlockOffsets(neighborsByBlock);
            auto mergedNeighbors = detail::prepareMergeBuffer(
                interactions.particleNeighbors(), neighborBlockOffsets);
            detail::launchPublishSearchBlocks(
                interactions.particleNeighbors(), neighborsByBlock, mergedNeighbors,
                neighborBlockOffsets);
            interactions.particleNeighborRanges().replaceRowsHost(std::move(particleNeighborRanges));
            launchWriteLevelSetParticleVerletReferencePoses(
                interactions.particleNeighborReferencePoses(), levelSetParticles);
            interactions.markParticleNeighborCacheValid();
        }

        /// Prepares current slave data in cached pair order, using one closest image for all master nodes.
        /// @tparam t_buildSurfaceNodeNeighbors Prepare reachability metadata or, if false, contact data.
        template <bool t_buildSurfaceNodeNeighbors>
        void prepareLevelSetParticleVerletCandidates(
            std::vector<LevelSetContactCandidate>& candidates,
            const LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const LevelSetParticle& masterParticle,
            const NeighborRange& particleNeighborRange,
            const Vec3& minimumBoundary,
            const Vec3& domainLength,
            const FixedArray<bool, 3>& periodicAxes)
        {
            candidates.clear();
            const auto& masterPosition = masterParticle.position();
            const bool usesPeriodicAxes = hasPeriodicAxes(periodicAxes);
            const Vec3 foldedMasterPosition = usesPeriodicAxes
                ? wrapPeriodicPosition(masterPosition, minimumBoundary, domainLength, periodicAxes)
                : masterPosition;
            for (int particleNeighborRow = particleNeighborRange.beginOffset();
                 particleNeighborRow < particleNeighborRange.endOffset(); ++particleNeighborRow)
            {
                const int slaveParticleIndex =
                    interactions.particleNeighbors().host(particleNeighborRow).neighborParticleIndex();
                const auto& slaveParticle = levelSetParticles.host(slaveParticleIndex);
                const int slaveGeometryIndex = slaveParticle.geometryIndex();
                const auto& slaveGeometry = geometries.geometry(slaveGeometryIndex);
                auto& candidate = candidates.emplace_back();
                candidate.slavePosition_ = slaveParticle.position();
                if (usesPeriodicAxes)
                {
                    FixedArray<int, 3> slaveImageIndex{};
                    candidate.slavePosition_ = computePeriodicSlavePosition(
                        slaveImageIndex, masterPosition, foldedMasterPosition, slaveParticle.position(),
                        minimumBoundary, domainLength, periodicAxes);
                }
                candidate.slaveOrientation_ = &slaveParticle.orientation();
                candidate.slaveGeometry_ = &slaveGeometry;
                if constexpr (t_buildSurfaceNodeNeighbors)
                {
                    if (slaveParticle.inverseMass() == 0)
                    {
                        candidate.slaveVerletEnvelopeAxis_ = slaveGeometry.verletEnvelopeAxis();
                    }
                    if (candidate.slaveVerletEnvelopeAxis_ == LevelSetVerletEnvelopeAxis::None)
                    {
                        candidate.sdfCellContactFlags_ = geometries.sdfCellContactFlagData(slaveGeometryIndex);
                    }
                }
                else
                {
                    candidate.signedDistanceSamples_ = geometries.signedDistanceData(slaveGeometryIndex);
                    candidate.pairEffectiveMass_ = computeEffectiveMass(
                        masterParticle.inverseMass(), slaveParticle.inverseMass());
                }
            }
        }

        /// Returns whether this buffered node can reach the slave envelope or a potentially active SDF cell.
        bool canLevelSetParticleSurfaceNodeReachContact(
            const LevelSetContactCandidate& candidate,
            const Vec3& surfaceNodeWorldPosition,
            Real surfaceNodeVerletSkin)
        {
            const auto& slaveGeometry = *candidate.slaveGeometry_;
            if (!hasBoundingSphereOverlap(
                    surfaceNodeWorldPosition, candidate.slavePosition_,
                    surfaceNodeVerletSkin, slaveGeometry.searchBoundingRadius()))
            {
                return false;
            }
            if (candidate.slaveVerletEnvelopeAxis_ != LevelSetVerletEnvelopeAxis::None)
            {
                // Cache every reachable part of the envelope so that a spin may expose a different active SDF cell.
                return overlapsLevelSetVerletEnvelope(
                    surfaceNodeWorldPosition, candidate.slavePosition_, *candidate.slaveOrientation_,
                    slaveGeometry.verletEnvelopeBounds(), candidate.slaveVerletEnvelopeAxis_,
                    slaveGeometry.verletEnvelopeBoundingRadius(), surfaceNodeVerletSkin);
            }
            const auto& sdfGridNodeCountsPerAxis = slaveGeometry.gridNodeCountsPerAxis();
            FixedArray<int, 3> minimumSdfCellCoordinates{}, maximumSdfCellCoordinates{};
            if (!computeBufferedSdfCellBounds(
                    minimumSdfCellCoordinates, maximumSdfCellCoordinates,
                    surfaceNodeWorldPosition, candidate.slavePosition_, *candidate.slaveOrientation_,
                    slaveGeometry.gridOrigin(), sdfGridNodeCountsPerAxis,
                    slaveGeometry.gridSpacing(), slaveGeometry.inverseGridSpacing(), surfaceNodeVerletSkin))
            {
                return false;
            }
            return hasPotentialContactInSdfCells(
                minimumSdfCellCoordinates, maximumSdfCellCoordinates, sdfGridNodeCountsPerAxis,
                candidate.sdfCellContactFlags_);
        }

        /// Builds a sparse surface-node cache from all buffered particle pairs in global node order.
        void launchBuildLevelSetParticleSurfaceNodeNeighbors(
            LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const Vec3& minimumBoundary,
            const Vec3& domainLength,
            const FixedArray<bool, 3>& periodicAxes,
            Real surfaceNodeVerletSkin)
        {
            interactions.invalidateSurfaceNodeNeighborCache();
            const int particleCount = static_cast<int>(levelSetParticles.size());
            const int searchBlockCount = detail::computeSearchBlockCount(particleCount);
            std::vector<std::vector<int>> activeNodesByBlock(searchBlockCount);
            std::vector<std::vector<NeighborRange>> nodeNeighborRangesByBlock(searchBlockCount);
            std::vector<std::vector<int>> neighborRowsByBlock(searchBlockCount);
            const auto& globalSurfaceNodeOffsets = interactions.globalSurfaceNodeOffsetsByLevelSetParticle();
            detail::launchSearchBlocks(
                [&](int blockIndex, int firstMasterParticleIndex, int masterParticleEndIndex)
                {
                    auto& blockActiveNodes = activeNodesByBlock[blockIndex];
                    auto& blockNodeNeighborRanges = nodeNeighborRangesByBlock[blockIndex];
                    auto& blockNeighborRows = neighborRowsByBlock[blockIndex];
                    std::vector<LevelSetContactCandidate> candidates;
                    for (int masterParticleIndex = firstMasterParticleIndex;
                         masterParticleIndex < masterParticleEndIndex; ++masterParticleIndex)
                    {
                        const auto& particleNeighborRange =
                            interactions.particleNeighborRanges().host(masterParticleIndex);
                        const int firstGlobalSurfaceNodeIndex = globalSurfaceNodeOffsets[masterParticleIndex];
                        const int globalSurfaceNodeEndIndex = globalSurfaceNodeOffsets[masterParticleIndex + 1];
                        if (particleNeighborRange.count() == 0 ||
                            firstGlobalSurfaceNodeIndex == globalSurfaceNodeEndIndex)
                        {
                            continue;
                        }
                        const auto& masterParticle = levelSetParticles.host(masterParticleIndex);
                        prepareLevelSetParticleVerletCandidates<true>(
                            candidates, interactions, levelSetParticles, geometries,
                            masterParticle, particleNeighborRange,
                            minimumBoundary, domainLength, periodicAxes);
                        const auto* surfaceNodes = &geometries.surfaceNode(masterParticle.geometryIndex(), 0);
                        for (int globalSurfaceNodeIndex = firstGlobalSurfaceNodeIndex;
                             globalSurfaceNodeIndex < globalSurfaceNodeEndIndex; ++globalSurfaceNodeIndex)
                        {
                            const auto& surfaceNode =
                                surfaceNodes[globalSurfaceNodeIndex - firstGlobalSurfaceNodeIndex];
                            const Vec3 surfaceNodeWorldPosition = masterParticle.position() +
                                rotateUnit(masterParticle.orientation(), surfaceNode.localPosition());
                            const auto firstNodeNeighborRow = blockNeighborRows.size();
                            for (int candidateIndex = 0;
                                 candidateIndex < particleNeighborRange.count(); ++candidateIndex)
                            {
                                if (canLevelSetParticleSurfaceNodeReachContact(
                                    candidates[candidateIndex], surfaceNodeWorldPosition, surfaceNodeVerletSkin))
                                {
                                    blockNeighborRows.push_back(particleNeighborRange.beginOffset() + candidateIndex);
                                }
                            }
                            const int neighborCount = static_cast<int>(blockNeighborRows.size() - firstNodeNeighborRow);
                            if (neighborCount > 0)
                            {
                                blockActiveNodes.push_back(globalSurfaceNodeIndex);
                                blockNodeNeighborRanges.emplace_back().setCount(neighborCount);
                            }
                        }
                    }
                },
                particleCount, searchBlockCount);

            auto& surfaceNodeNeighborCache = interactions.surfaceNodeNeighbors();
            const auto nodeBlockOffsets = detail::computeSearchBlockOffsets(activeNodesByBlock);
            // Each active node contributes exactly one range in the same block order.
            std::vector<NeighborRange> nodeNeighborRanges;
            if (searchBlockCount == 1)
            {
                nodeNeighborRanges = std::move(nodeNeighborRangesByBlock.front());
            }
            else if (searchBlockCount > 1)
            {
                nodeNeighborRanges.reserve(nodeBlockOffsets.back());
                for (const auto& blockNodeNeighborRanges : nodeNeighborRangesByBlock)
                {
                    nodeNeighborRanges.insert(
                        nodeNeighborRanges.end(), blockNodeNeighborRanges.begin(), blockNodeNeighborRanges.end());
                }
            }
            NeighborRange::computeEndOffsets(nodeNeighborRanges);
            const auto neighborBlockOffsets = detail::computeSearchBlockOffsets(neighborRowsByBlock);
            auto mergedNodes = detail::prepareMergeBuffer(
                surfaceNodeNeighborCache.activeGlobalSurfaceNodeIndices(), nodeBlockOffsets);
            auto mergedNeighborRows = detail::prepareMergeBuffer(
                surfaceNodeNeighborCache.particleNeighborRowIndices(), neighborBlockOffsets);
            detail::launchPublishSearchBlocks(
                surfaceNodeNeighborCache.activeGlobalSurfaceNodeIndices(), activeNodesByBlock,
                mergedNodes, nodeBlockOffsets);
            detail::launchPublishSearchBlocks(
                surfaceNodeNeighborCache.particleNeighborRowIndices(), neighborRowsByBlock, mergedNeighborRows,
                neighborBlockOffsets);
            surfaceNodeNeighborCache.nodeNeighborRanges().replaceRowsHost(std::move(nodeNeighborRanges));
            launchWriteLevelSetParticleVerletReferencePoses(
                interactions.surfaceNodeNeighborReferencePoses(), levelSetParticles);
            interactions.markSurfaceNodeNeighborCacheValid();
        }

        /// Expands a compact scan in increasing global node order, giving each skipped node an empty range.
        /// @param[in,out] globalNodeContactRanges Full table also used for history capture.
        /// @param surfaceNodeNeighborCache Provides the global row of each active node.
        /// @param activeNodeContactRanges Scanned contact ranges in active-node order.
        void launchExpandActiveNodeContactRanges(
            NeighborRangeStorage& globalNodeContactRanges,
            const LevelSetParticleSurfaceNodeNeighborStorage& surfaceNodeNeighborCache,
            const std::vector<NeighborRange>& activeNodeContactRanges)
        {
#if FUNDEMGAMMA_HAS_CUDA
            globalNodeContactRanges.invalidateRowsDevice();
#endif
            const auto globalSurfaceNodeCount = globalNodeContactRanges.size();
            if (globalSurfaceNodeCount == 0)
            {
                return;
            }
            const auto* activeGlobalSurfaceNodeIndices =
                activeNodeContactRanges.empty() ? nullptr
                    : &surfaceNodeNeighborCache.activeGlobalSurfaceNodeIndices().host(0);
            auto* globalNodeRangeData = &globalNodeContactRanges.host(0);
            constexpr std::size_t k_nodesPerBlock = 16384;
            const auto searchBlockCount = 1 + (globalSurfaceNodeCount - 1) / k_nodesPerBlock;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(searchBlockCount > 1)
#endif
            for (std::size_t blockIndex = 0; blockIndex < searchBlockCount; ++blockIndex)
            {
                std::size_t nextGlobalNodeIndex = blockIndex * k_nodesPerBlock;
                const auto globalNodeEndIndex = std::min(globalSurfaceNodeCount, nextGlobalNodeIndex + k_nodesPerBlock);
                std::size_t activeSurfaceNodeRow = 0;
                if (activeGlobalSurfaceNodeIndices != nullptr)
                {
                    const auto* firstActiveNodeInBlock = std::lower_bound(
                        activeGlobalSurfaceNodeIndices, activeGlobalSurfaceNodeIndices + activeNodeContactRanges.size(),
                        static_cast<int>(nextGlobalNodeIndex));
                    activeSurfaceNodeRow =
                        static_cast<std::size_t>(firstActiveNodeInBlock - activeGlobalSurfaceNodeIndices);
                }
                NeighborRange emptyContactRange;
                if (activeSurfaceNodeRow > 0)
                {
                    emptyContactRange.setEndOffset(activeNodeContactRanges[activeSurfaceNodeRow - 1].endOffset());
                }
                while (activeSurfaceNodeRow < activeNodeContactRanges.size())
                {
                    const auto globalSurfaceNodeIndex =
                        static_cast<std::size_t>(activeGlobalSurfaceNodeIndices[activeSurfaceNodeRow]);
                    if (globalSurfaceNodeIndex >= globalNodeEndIndex)
                    {
                        break;
                    }
                    std::fill(
                        globalNodeRangeData + nextGlobalNodeIndex,
                        globalNodeRangeData + globalSurfaceNodeIndex, emptyContactRange);
                    globalNodeRangeData[globalSurfaceNodeIndex] = activeNodeContactRanges[activeSurfaceNodeRow];
                    emptyContactRange.setEndOffset(activeNodeContactRanges[activeSurfaceNodeRow].endOffset());
                    nextGlobalNodeIndex = globalSurfaceNodeIndex + 1;
                    ++activeSurfaceNodeRow;
                }
                std::fill(
                    globalNodeRangeData + nextGlobalNodeIndex,
                    globalNodeRangeData + globalNodeEndIndex, emptyContactRange);
            }
        }

        /// Detects and publishes current contacts using the selected buffered candidate tables.
        int launchDetectLevelSetParticleVerletContacts(
            LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const Vec3& minimumBoundary,
            const Vec3& domainLength,
            const FixedArray<bool, 3>& periodicAxes,
            bool useSurfaceNodeNeighbors)
        {
            const int particleCount = static_cast<int>(levelSetParticles.size());
            const int searchBlockCount = detail::computeSearchBlockCount(particleCount);
            auto& contactsByBlock = interactions.contactSearchBlocksHost();
            detail::resetSearchBlocks(contactsByBlock, searchBlockCount);
            auto& nodeContactRanges = interactions.contactRangeScratchHost();
            const auto globalSurfaceNodeCount = interactions.globalSurfaceNodes().size();
            const auto& globalSurfaceNodeOffsets = interactions.globalSurfaceNodeOffsetsByLevelSetParticle();
            const auto& surfaceNodeNeighborCache = interactions.surfaceNodeNeighbors();
            const auto& activeGlobalSurfaceNodeIndices = surfaceNodeNeighborCache.activeGlobalSurfaceNodeIndices();
            const auto& nodeNeighborRanges = surfaceNodeNeighborCache.nodeNeighborRanges();
            const auto& particleNeighborRowIndices = surfaceNodeNeighborCache.particleNeighborRowIndices();
            const auto& particleNeighborRanges = interactions.particleNeighborRanges();
            auto& particleNeighbors = interactions.particleNeighbors();
            const int activeSurfaceNodeCount = static_cast<int>(activeGlobalSurfaceNodeIndices.size());
            // Keep the dense scan when most nodes are active to avoid a second pass over a nearly full table.
            const bool useCompactContactRanges =
                useSurfaceNodeNeighbors && activeGlobalSurfaceNodeIndices.size() <= globalSurfaceNodeCount / 2;
            if (useCompactContactRanges)
            {
                nodeContactRanges.resize(activeGlobalSurfaceNodeIndices.size());
            }
            else
            {
                nodeContactRanges.assign(globalSurfaceNodeCount, NeighborRange{});
            }
            detail::launchSearchBlocks(
                [&](int blockIndex, int firstMasterParticleIndex, int masterParticleEndIndex)
                {
                    auto& blockContacts = contactsByBlock[blockIndex];
                    std::vector<LevelSetContactCandidate> candidates;
                    std::vector<int> candidateIndicesByContact;
                    int activeSurfaceNodeRow = 0;
                    if (useSurfaceNodeNeighbors && activeSurfaceNodeCount > 0)
                    {
                        const auto* firstActiveNode = &activeGlobalSurfaceNodeIndices.host(0);
                        const auto* nextActiveNode = std::lower_bound(
                            firstActiveNode, firstActiveNode + activeSurfaceNodeCount,
                            globalSurfaceNodeOffsets[firstMasterParticleIndex]);
                        activeSurfaceNodeRow = static_cast<int>(nextActiveNode - firstActiveNode);
                    }
                    for (int masterParticleIndex = firstMasterParticleIndex;
                         masterParticleIndex < masterParticleEndIndex; ++masterParticleIndex)
                    {
                        const auto& particleNeighborRange = particleNeighborRanges.host(masterParticleIndex);
                        if (particleNeighborRange.count() == 0)
                        {
                            continue;
                        }
                        auto* masterNeighbors = &particleNeighbors.host(particleNeighborRange.beginOffset());
                        for (int candidateIndex = 0; candidateIndex < particleNeighborRange.count(); ++candidateIndex)
                        {
                            auto& particleNeighbor = masterNeighbors[candidateIndex];
                            particleNeighbor.setTotalContactArea(0);
                            particleNeighbor.setTotalPenetratingNodeArea(0);
                        }
                        const int firstGlobalSurfaceNodeIndex = globalSurfaceNodeOffsets[masterParticleIndex];
                        const int globalSurfaceNodeEndIndex = globalSurfaceNodeOffsets[masterParticleIndex + 1];
                        if (firstGlobalSurfaceNodeIndex == globalSurfaceNodeEndIndex ||
                            (useSurfaceNodeNeighbors &&
                             (activeSurfaceNodeRow == activeSurfaceNodeCount ||
                              activeGlobalSurfaceNodeIndices.host(activeSurfaceNodeRow) >=
                                  globalSurfaceNodeEndIndex)))
                        {
                            continue;
                        }
                        const auto& masterParticle = levelSetParticles.host(masterParticleIndex);
                        prepareLevelSetParticleVerletCandidates<false>(
                            candidates, interactions, levelSetParticles, geometries,
                            masterParticle, particleNeighborRange,
                            minimumBoundary, domainLength, periodicAxes);
                        const auto* surfaceNodes = &geometries.surfaceNode(masterParticle.geometryIndex(), 0);
                        const auto firstMasterContactRow = blockContacts.size();
                        candidateIndicesByContact.clear();
                        const auto recordNodeContacts = [&](
                            int globalSurfaceNodeIndex, int contactRangeRow, int candidateCount,
                            const int* particleNeighborRows)
                        {
                            const auto& surfaceNode =
                                surfaceNodes[globalSurfaceNodeIndex - firstGlobalSurfaceNodeIndex];
                            const int nodeContactCount = detectLevelSetNodeContacts(
                                blockContacts, candidateIndicesByContact, interactions, candidates,
                                masterParticle, surfaceNode, masterNeighbors, masterParticleIndex,
                                globalSurfaceNodeIndex, candidateCount, particleNeighborRows,
                                particleNeighborRange.beginOffset());
                            nodeContactRanges[contactRangeRow].setCount(nodeContactCount);
                        };
                        if (useSurfaceNodeNeighbors)
                        {
                            while (activeSurfaceNodeRow < activeSurfaceNodeCount)
                            {
                                const int globalSurfaceNodeIndex =
                                    activeGlobalSurfaceNodeIndices.host(activeSurfaceNodeRow);
                                if (globalSurfaceNodeIndex >= globalSurfaceNodeEndIndex)
                                {
                                    break;
                                }
                                const auto& nodeNeighbors = nodeNeighborRanges.host(activeSurfaceNodeRow);
                                const int contactRangeRow =
                                    useCompactContactRanges ? activeSurfaceNodeRow : globalSurfaceNodeIndex;
                                recordNodeContacts(
                                    globalSurfaceNodeIndex, contactRangeRow, nodeNeighbors.count(),
                                    &particleNeighborRowIndices.host(nodeNeighbors.beginOffset()));
                                ++activeSurfaceNodeRow;
                            }
                        }
                        else
                        {
                            for (int globalSurfaceNodeIndex = firstGlobalSurfaceNodeIndex;
                                 globalSurfaceNodeIndex < globalSurfaceNodeEndIndex; ++globalSurfaceNodeIndex)
                            {
                                recordNodeContacts(
                                    globalSurfaceNodeIndex, globalSurfaceNodeIndex,
                                    particleNeighborRange.count(), nullptr);
                            }
                        }
                        if (!candidateIndicesByContact.empty())
                        {
                            assignLevelSetNodeEffectiveMasses(
                                candidateIndicesByContact, candidates, &blockContacts[firstMasterContactRow],
                                masterNeighbors);
                        }
                    }
                },
                particleCount, searchBlockCount);

            const int totalContactCount = NeighborRange::computeEndOffsets(nodeContactRanges);
            const auto contactBlockOffsets = detail::computeSearchBlockOffsets(contactsByBlock);
            auto mergedContacts = detail::prepareMergeBuffer(
                interactions.contacts(), contactBlockOffsets);
            detail::launchPublishSearchBlocks(
                interactions.contacts(), contactsByBlock, mergedContacts, contactBlockOffsets);
            if (useCompactContactRanges)
            {
                launchExpandActiveNodeContactRanges(
                    interactions.nodeContactRanges(), surfaceNodeNeighborCache, nodeContactRanges);
            }
            else
            {
                interactions.nodeContactRanges().swapRowsHost(nodeContactRanges);
            }
            return totalContactCount;
        }
    } // namespace

    void launchCheckLevelSetParticleVerletNeighbors(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin)
    {
        if (!interactions.hasValidParticleNeighborCache())
        {
            return;
        }
        if (launchComputeLevelSetRelativeDisplacementBound(
                interactions.particleNeighborReferencePoses(),
                levelSetParticles, geometries, false) >= particleVerletSkin)
        {
            interactions.invalidateParticleNeighborCache();
        }
        else if (surfaceNodeVerletSkin > 0 && interactions.hasValidSurfaceNodeNeighborCache() &&
                 launchComputeLevelSetRelativeDisplacementBound(
                     interactions.surfaceNodeNeighborReferencePoses(),
                     levelSetParticles, geometries, true) >= surfaceNodeVerletSkin)
        {
            interactions.invalidateSurfaceNodeNeighborCache();
        }
    }

    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin)
    {
        if (particleVerletSkin == 0)
        {
            return launchSearchLevelSetLevelSetContacts(
                interactions, levelSetParticles, geometries, levelSetParticleSpatialGrid,
                domainLength, periodicAxes);
        }
        if (!interactions.hasValidParticleNeighborCache())
        {
            launchBuildLevelSetParticleNeighbors(
                interactions, levelSetParticles, geometries, levelSetParticleSpatialGrid,
                domainLength, periodicAxes, particleVerletSkin);
        }
        const bool useSurfaceNodeNeighbors = surfaceNodeVerletSkin > 0;
        if (useSurfaceNodeNeighbors && !interactions.hasValidSurfaceNodeNeighborCache())
        {
            launchBuildLevelSetParticleSurfaceNodeNeighbors(
                interactions, levelSetParticles, geometries, levelSetParticleSpatialGrid.minimumBoundary(),
                domainLength, periodicAxes, surfaceNodeVerletSkin);
        }
        return launchDetectLevelSetParticleVerletContacts(
            interactions, levelSetParticles, geometries, levelSetParticleSpatialGrid.minimumBoundary(),
            domainLength, periodicAxes, useSurfaceNodeNeighbors);
    }

    int launchSearchLevelSetParticleVerletContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetParticleSpatialGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real particleVerletSkin,
        Real surfaceNodeVerletSkin)
    {
        if (particleVerletSkin > 0)
        {
            launchCheckLevelSetParticleVerletNeighbors(
                interactions, levelSetParticles, geometries, particleVerletSkin, surfaceNodeVerletSkin);
        }
        return launchSearchLevelSetLevelSetContacts(
            interactions, levelSetParticles, geometries, levelSetParticleSpatialGrid,
            domainLength, periodicAxes, particleVerletSkin, surfaceNodeVerletSkin);
    }
} // namespace fundem
