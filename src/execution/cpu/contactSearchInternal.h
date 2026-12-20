/// @file contactSearchInternal.h
#pragma once

#include "contactSearch.h"

#include "execution/sharedCore/contactDetection.h"
#include "execution/sharedCore/periodicBoundary.h"
#include "execution/sharedCore/periodicGridSearch.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

namespace fundem
{
    namespace detail
    {
        /// Chooses the number of contiguous search blocks, with up to four blocks per OpenMP worker.
        /// Empty input produces zero blocks. A nonempty serial search uses one block.
        int computeSearchBlockCount(int searchOwnerCount);

        /// Runs the search callback on disjoint half-open owner ranges and waits for all blocks.
        /// Rethrows a block exception on the calling thread after the parallel region finishes.
        /// @param searchBlock Callback taking the block index, first owner index and exclusive owner end.
        void launchSearchBlocks(
            const std::function<void(int, int, int)>& searchBlock,
            int searchOwnerCount,
            int searchBlockCount);

        /// Prepares one reusable vector for each owner block, keeping its previous capacity.
        /// @tparam t_row Candidate or contact record collected by the search.
        template <class t_row>
        void resetSearchBlocks(std::vector<std::vector<t_row>>& rowsByBlock, int searchBlockCount)
        {
            rowsByBlock.resize(static_cast<std::size_t>(searchBlockCount));
            for (auto& blockRows : rowsByBlock)
            {
                blockRows.clear();
            }
        }

        /// Returns the start of each block in the merged table, in original owner order.
        /// @tparam t_row Candidate or contact record collected by the search.
        template <class t_row>
        std::vector<std::size_t> computeSearchBlockOffsets(const std::vector<std::vector<t_row>>& rowsByBlock)
        {
            if (rowsByBlock.size() <= 1)
            {
                return {};
            }
            std::vector<std::size_t> blockOffsets;
            blockOffsets.reserve(rowsByBlock.size());
            std::size_t mergedRowOffset = 0;
            for (const auto& blockRows : rowsByBlock)
            {
                blockOffsets.push_back(mergedRowOffset);
                mergedRowOffset += blockRows.size();
            }
            return blockOffsets;
        }

        /// Allocates a merge buffer when several blocks will exceed the destination host capacity.
        /// Call before publishing any of the affected tables so allocation failure keeps old rows intact.
        /// @tparam t_row Candidate or contact record stored by the destination and search blocks.
        template <class t_row>
        std::vector<t_row> prepareMergeBuffer(
            const HostDeviceStorage<t_row>& destination, int totalRowCount, int searchBlockCount)
        {
            std::vector<t_row> mergedRows;
            if (searchBlockCount > 1 && static_cast<std::size_t>(totalRowCount) > destination.capacityHost())
            {
                mergedRows.reserve(totalRowCount);
            }
            return mergedRows;
        }

        /// Publishes block results in owner order, moving larger batches into disjoint ranges in parallel.
        /// @tparam t_row Candidate or contact record with nonthrowing construction and move assignment.
        /// @param[in,out] destination Host table receiving the merged rows.
        /// @param[in,out] rowsByBlock Search results retained for reuse after the merge.
        /// @param[in,out] mergedRows Reserved scratch space when the destination needs to grow.
        /// @param blockOffsets Starting rows of the blocks in the merged table.
        /// @param totalRowCount Total after the checked range scan.
        template <class t_row>
        void launchPublishSearchBlocks(
            HostDeviceStorage<t_row>& destination,
            std::vector<std::vector<t_row>>& rowsByBlock,
            std::vector<t_row>& mergedRows,
            const std::vector<std::size_t>& blockOffsets,
            int totalRowCount) noexcept
        {
            static_assert(std::is_nothrow_default_constructible_v<t_row> && std::is_nothrow_move_assignable_v<t_row>);
            const auto searchBlockCount = static_cast<int>(rowsByBlock.size());
            if (searchBlockCount == 1)
            {
                destination.swapRowsHost(rowsByBlock.front());
                return;
            }
            if (mergedRows.capacity() == 0)
            {
                destination.swapRowsHost(mergedRows);
            }
            else
            {
                // Release the smaller destination before initializing the replacement rows.
                destination.replaceRowsHost({});
            }
            mergedRows.resize(static_cast<std::size_t>(totalRowCount));
#ifdef _OPENMP
            constexpr int k_parallelMergeRowCount = 32768;
#pragma omp parallel for schedule(static) num_threads(std::clamp(searchBlockCount, 1, omp_get_max_threads())) \
    if(totalRowCount >= k_parallelMergeRowCount)
#endif
            for (int blockIndex = 0; blockIndex < searchBlockCount; ++blockIndex)
            {
                auto& blockRows = rowsByBlock[blockIndex];
                std::move(blockRows.begin(), blockRows.end(), mergedRows.begin() + blockOffsets[blockIndex]);
                blockRows.clear();
            }
            destination.swapRowsHost(mergedRows);
        }

        /// Looks up the contact in its owner range and restores its previous spring state on a match.
        /// @tparam t_contact Sphere-related or level-set node contact accepted by the batch history record.
        /// @tparam t_batch Interaction batch exposing the matching range and history tables.
        /// @param[in,out] contact Newly detected contact. Its current spring state is retained on a miss.
        template <class t_contact, class t_batch>
        void restoreContactHistory(t_contact& contact, const t_batch& interactions, int historyOwnerIndex)
        {
            const auto& historyRanges = interactions.contactHistoryRanges();
            const int historyBeginOffset = historyOwnerIndex == 0 ? 0 : historyRanges.host(historyOwnerIndex - 1);
            const int historyEndOffset = historyRanges.host(historyOwnerIndex);
            for (int historyRow = historyBeginOffset; historyRow < historyEndOffset; ++historyRow)
            {
                if (interactions.contactHistories().host(historyRow).tryRestore(contact))
                {
                    break;
                }
            }
        }

        /// Stores the ordered particle indices, world contact point, contact normal and overlap.
        /// @param[out] contact Contact record whose pair and geometry fields are written.
        /// @param contactNormal Unit normal from slave to master in world coordinates.
        /// @param overlap Nonnegative penetration depth [m].
        inline void setContactPairAndGeometry(
            Contact& contact,
            const Vec3& contactPoint,
            const Vec3& contactNormal,
            Real overlap,
            int masterParticleIndex,
            int slaveParticleIndex)
        {
            contact.setParticleIndices(masterParticleIndex, slaveParticleIndex);
            contact.setPoint(contactPoint);
            contact.setNormal(contactNormal);
            contact.setOverlap(overlap);
        }

        /// Locates a world query in the slave SDF grid and reads its eight corner samples on the host.
        /// @tparam t_getSignedDistanceSamples Callable returning the slave's contiguous samples on a hit.
        /// @param[out] nearestSdfGridNodeOffset Signed offsets from the nearest SDF nodes in grid spacings.
        /// @param[out] sdfCornerSignedDistances Signed distances in x-fastest corner order [m].
        /// @param queryWorldPosition Center of the sphere or the master node [m].
        /// @param slavePosition Slave center at its selected world-space image [m].
        /// @param slaveOrientation Local-to-world slave orientation.
        /// @param slaveGeometry Slave field metadata.
        /// @param getSignedDistanceSamples Accesses the field after the SDF cell has been located.
        /// @param queryBoundingRadius Broad-phase radius of the sphere or zero for a node query [m].
        /// @param useSphereContactEnvelope True for a sphere query against an infinite-mass slave.
        /// @return True when an SDF cell is found. Both outputs remain unchanged on a miss.
        template <class t_getSignedDistanceSamples>
        bool sampleSlaveSdfCell(
            Vec3& nearestSdfGridNodeOffset,
            Real (&sdfCornerSignedDistances)[8],
            const Vec3& queryWorldPosition,
            const Vec3& slavePosition,
            const Quaternion& slaveOrientation,
            const LevelSetGeometry& slaveGeometry,
            const t_getSignedDistanceSamples& getSignedDistanceSamples,
            Real queryBoundingRadius,
            bool useSphereContactEnvelope = false)
        {
            const auto envelopeAxis = useSphereContactEnvelope
                ? slaveGeometry.verletEnvelopeAxis() : LevelSetVerletEnvelopeAxis::None;
            const auto* envelopeBounds = envelopeAxis != LevelSetVerletEnvelopeAxis::None
                ? &slaveGeometry.sphereContactEnvelopeBounds() : nullptr;
            int sdfCornerNodeIndices[8];
            if (!findSdfContactCell(
                sdfCornerNodeIndices, nearestSdfGridNodeOffset,
                queryWorldPosition,
                slavePosition, slaveOrientation,
                slaveGeometry.gridOrigin(), slaveGeometry.gridNodeCountsPerAxis(),
                slaveGeometry.gridSpacing(), slaveGeometry.inverseGridSpacing(),
                queryBoundingRadius, slaveGeometry.searchBoundingRadius(), envelopeBounds, envelopeAxis))
            {
                return false;
            }
            const Real* signedDistanceSamples = getSignedDistanceSamples();
            for (int sdfCornerIndex = 0; sdfCornerIndex < 8; ++sdfCornerIndex)
            {
                sdfCornerSignedDistances[sdfCornerIndex] =
                    signedDistanceSamples[sdfCornerNodeIndices[sdfCornerIndex]];
            }
            return true;
        }

        /// Appends one sphere-related contact with its effective properties and previous spring state.
        /// @param[in,out] blockContacts Contact rows already collected by the search block.
        inline void appendSphereRelatedContact(
            std::vector<SphereRelatedContact>& blockContacts,
            const SphereRelatedInteractionStorage& interactions,
            const Vec3& contactPoint,
            const Vec3& contactNormal,
            int masterParticleIndex,
            int slaveParticleIndex,
            Real overlap,
            Real effectiveRadius,
            Real effectiveMass)
        {
            auto& contact = blockContacts.emplace_back();
            setContactPairAndGeometry(
                contact,
                contactPoint, contactNormal, overlap,
                masterParticleIndex, slaveParticleIndex);
            contact.setEffectiveRadius(effectiveRadius);
            contact.setEffectiveMass(effectiveMass);
            restoreContactHistory(contact, interactions, masterParticleIndex);
        }

        /// Visits candidate images. A null domain length selects a nonperiodic spatial grid.
        /// @tparam t_slaveStorage Table containing the original candidate particles.
        /// @tparam t_visitCandidate Callable receiving the slave index, particle and image position.
        template <class t_slaveStorage, class t_visitCandidate>
        void visitContactCandidates(
            const SpatialGridStorage& spatialGrid,
            const t_slaveStorage& slaveParticles,
            const Vec3& masterPosition,
            const std::array<int, SpatialGridStorage::k_maximumGridLevelCount>& spatialCellRowEndsByGridLevel,
            const t_visitCandidate& visitCandidate,
            Real masterSearchRadius,
            int firstSpatialGridLevelIndex,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes)
        {
            if (domainLength == nullptr)
            {
                visitGridCandidates(
                    spatialGrid, masterPosition, spatialCellRowEndsByGridLevel,
                    [&](int slaveParticleIndex)
                    {
                        const auto& slaveParticle = slaveParticles.host(slaveParticleIndex);
                        visitCandidate(slaveParticleIndex, slaveParticle, slaveParticle.position());
                    },
                    masterSearchRadius, firstSpatialGridLevelIndex);
                return;
            }

            Real maximumSlaveSearchRadius = 0;
            for (int spatialGridLevelIndex = firstSpatialGridLevelIndex;
                 spatialGridLevelIndex < spatialGrid.gridLevelCount(); ++spatialGridLevelIndex)
            {
                maximumSlaveSearchRadius = std::max(
                    maximumSlaveSearchRadius, spatialGrid.gridLevel(spatialGridLevelIndex).maximumSearchRadius_);
            }
            const auto& minimumBoundary = spatialGrid.minimumBoundary();
            const Vec3 foldedMasterPosition =
                wrapPeriodicPosition(masterPosition, minimumBoundary, *domainLength, *periodicAxes);
            const Real maximumPairSearchRadius = masterSearchRadius + maximumSlaveSearchRadius;
            FixedArray<int, 3> minimumSlaveImageIndex{}, maximumSlaveImageIndex{};
            const Real imageRoundoff = computePeriodicQueryImageBounds(
                minimumSlaveImageIndex, maximumSlaveImageIndex,
                foldedMasterPosition, minimumBoundary, *domainLength, *periodicAxes, maximumPairSearchRadius);
            for (int slaveImageZ = minimumSlaveImageIndex[2];
                 slaveImageZ <= maximumSlaveImageIndex[2]; ++slaveImageZ)
            {
                for (int slaveImageY = minimumSlaveImageIndex[1];
                     slaveImageY <= maximumSlaveImageIndex[1]; ++slaveImageY)
                {
                    for (int slaveImageX = minimumSlaveImageIndex[0];
                         slaveImageX <= maximumSlaveImageIndex[0]; ++slaveImageX)
                    {
                        const FixedArray<int, 3> querySlaveImageIndex{slaveImageX, slaveImageY, slaveImageZ};
                        const Vec3 spatialQueryPosition = computePeriodicSpatialQueryPosition(
                            foldedMasterPosition, *domainLength, querySlaveImageIndex);
                        const Real spatialQueryRadius = slaveImageX == 0 && slaveImageY == 0 && slaveImageZ == 0
                            ? masterSearchRadius : masterSearchRadius + imageRoundoff;
                        visitGridCandidates(
                            spatialGrid, spatialQueryPosition, spatialCellRowEndsByGridLevel,
                            [&](int slaveParticleIndex)
                            {
                                const auto& slaveParticle = slaveParticles.host(slaveParticleIndex);
                                FixedArray<int, 3> slaveImageIndex{};
                                const Vec3 slaveImagePosition = computePeriodicSlavePosition(
                                    slaveImageIndex, masterPosition, foldedMasterPosition, slaveParticle.position(),
                                    minimumBoundary, *domainLength, *periodicAxes);
                                if (slaveImageIndex == querySlaveImageIndex)
                                {
                                    visitCandidate(slaveParticleIndex, slaveParticle, slaveImagePosition);
                                }
                            },
                            spatialQueryRadius, firstSpatialGridLevelIndex);
                    }
                }
            }
        }

        /// Rebuilds candidate ranges and the matching reference centers for either sphere-owned search.
        /// @tparam t_collectNeighbors Appends eligible slave indices for one original sphere to its block.
        /// @param[in,out] verletNeighbors Invalid cache with reference slots for all spheres.
        template <class t_collectNeighbors>
        void launchBuildSphereVerletNeighbors(
            SphereRelatedVerletStorage& verletNeighbors,
            const SphereStorage& spheres,
            const t_collectNeighbors& collectNeighbors)
        {
            const int sphereCount = static_cast<int>(spheres.size());
            const int searchBlockCount = computeSearchBlockCount(sphereCount);
            std::vector<std::vector<int>> neighborsByBlock(searchBlockCount);
            std::vector<NeighborRange> neighborRanges(sphereCount);
            auto& masterReferencePositions = verletNeighbors.masterReferencePositions();

            launchSearchBlocks(
                [&](int blockIndex, int firstMasterParticleIndex, int masterParticleEndIndex)
                {
                    auto& blockNeighbors = neighborsByBlock[blockIndex];
                    for (int masterParticleIndex = firstMasterParticleIndex;
                         masterParticleIndex < masterParticleEndIndex; ++masterParticleIndex)
                    {
                        const auto& masterSphere = spheres.host(masterParticleIndex);
                        masterReferencePositions.host(masterParticleIndex) = masterSphere.position();
                        const auto firstMasterNeighborRow = blockNeighbors.size();
                        collectNeighbors(blockNeighbors, masterSphere, masterParticleIndex);
                        neighborRanges[masterParticleIndex].setCount(
                            static_cast<int>(blockNeighbors.size() - firstMasterNeighborRow));
                    }
                },
                sphereCount, searchBlockCount);

            const int neighborCount = NeighborRange::computeEndOffsets(neighborRanges);
            const auto neighborBlockOffsets = computeSearchBlockOffsets(neighborsByBlock);
            auto mergedNeighbors = prepareMergeBuffer(
                verletNeighbors.slaveParticleIndices(), neighborCount, searchBlockCount);
            launchPublishSearchBlocks(
                verletNeighbors.slaveParticleIndices(), neighborsByBlock, mergedNeighbors,
                neighborBlockOffsets, neighborCount);
            verletNeighbors.neighborRanges().replaceRowsHost(std::move(neighborRanges));
            verletNeighbors.markNeighborsValid();
        }

        /// Searches sphere-related contacts in parallel and publishes contacts with one range per owner.
        /// @tparam t_findContacts Callable that appends contacts for a sphere index to a block buffer.
        /// @param[in,out] interactions Batch whose current contacts and ranges are replaced on success.
        /// @return Number of current contact rows.
        template <class t_findContacts>
        int launchSearchSphereContacts(
            SphereRelatedInteractionStorage& interactions,
            const t_findContacts& findContactsForSphere,
            std::size_t sphereCount)
        {
            const int masterSphereCount = static_cast<int>(sphereCount);
            const int searchBlockCount = computeSearchBlockCount(masterSphereCount);
            auto& contactsByBlock = interactions.contactSearchBlocksHost();
            resetSearchBlocks(contactsByBlock, searchBlockCount);
            auto& sphereContactRanges = interactions.contactRangeScratchHost();
            sphereContactRanges.resize(masterSphereCount);
            launchSearchBlocks(
                [&](int blockIndex, int firstMasterParticleIndex, int masterParticleEndIndex)
                {
                    auto& blockContacts = contactsByBlock[blockIndex];
                    for (int masterParticleIndex = firstMasterParticleIndex;
                         masterParticleIndex < masterParticleEndIndex; ++masterParticleIndex)
                    {
                        const auto firstMasterContactRow = blockContacts.size();
                        findContactsForSphere(blockContacts, masterParticleIndex);
                        sphereContactRanges[masterParticleIndex].setCount(
                            static_cast<int>(blockContacts.size() - firstMasterContactRow));
                    }
                },
                masterSphereCount, searchBlockCount);
            const int totalContactCount = NeighborRange::computeEndOffsets(sphereContactRanges);
            const auto contactBlockOffsets = computeSearchBlockOffsets(contactsByBlock);
            auto mergedContacts = prepareMergeBuffer(interactions.contacts(), totalContactCount, searchBlockCount);
            launchPublishSearchBlocks(
                interactions.contacts(), contactsByBlock, mergedContacts, contactBlockOffsets, totalContactCount);
            interactions.contactRanges().swapRowsHost(sphereContactRanges);
            return totalContactCount;
        }

        /// Detects current contacts from a sphere-owned cache, with one nearest image per pair.
        /// @tparam t_slaveStorage Sphere or level-set storage in original particle order.
        /// @tparam t_detectContact Callback testing one cached pair and appending a hit to the block.
        template <class t_slaveStorage, class t_detectContact>
        int launchDetectSphereVerletContacts(
            SphereRelatedInteractionStorage& interactions,
            const SphereRelatedVerletStorage& verletNeighbors,
            const SphereStorage& spheres,
            const t_slaveStorage& slaveParticles,
            const Vec3& minimumBoundary,
            const Vec3& domainLength,
            const FixedArray<bool, 3>& periodicAxes,
            const t_detectContact& detectContact)
        {
            const bool usesPeriodicAxes = hasPeriodicAxes(periodicAxes);
            const auto& slaveParticleIndices = verletNeighbors.slaveParticleIndices();
            return launchSearchSphereContacts(
                interactions,
                [&](std::vector<SphereRelatedContact>& blockContacts, int masterParticleIndex)
                {
                    const auto& neighborRange = verletNeighbors.neighborRanges().host(masterParticleIndex);
                    if (neighborRange.count() == 0)
                    {
                        return;
                    }
                    const auto& masterSphere = spheres.host(masterParticleIndex);
                    const auto& masterPosition = masterSphere.position();
                    const Vec3 foldedMasterPosition = usesPeriodicAxes
                        ? wrapPeriodicPosition(masterPosition, minimumBoundary, domainLength, periodicAxes)
                        : masterPosition;
                    for (int neighborRow = neighborRange.beginOffset(); neighborRow < neighborRange.endOffset();
                         ++neighborRow)
                    {
                        const int slaveParticleIndex = slaveParticleIndices.host(neighborRow);
                        const auto& slaveParticle = slaveParticles.host(slaveParticleIndex);
                        Vec3 slavePosition = slaveParticle.position();
                        if (usesPeriodicAxes)
                        {
                            FixedArray<int, 3> slaveImageIndex{};
                            slavePosition = computePeriodicSlavePosition(
                                slaveImageIndex, masterPosition, foldedMasterPosition, slavePosition,
                                minimumBoundary, domainLength, periodicAxes);
                        }
                        detectContact(
                            blockContacts, masterSphere, slaveParticle, slavePosition,
                            masterParticleIndex, slaveParticleIndex);
                    }
                },
                spheres.size());
        }
    } // namespace detail
} // namespace fundem
