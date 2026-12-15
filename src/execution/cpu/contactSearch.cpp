/// @file contactSearch.cpp
#include "contactSearch.h"

#include "execution/cpu/updateParticleGridCellMapping.h"
#include "execution/sharedCore/contactDetection.h"
#include "execution/sharedCore/levelSetParticleVerlet.h"
#include "execution/sharedCore/periodicBoundary.h"
#include "execution/sharedCore/periodicGridSearch.h"
#include "interaction/types/LevelSetContactCandidate.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

namespace fundem
{
    std::array<int, SpatialGridStorage::k_maximumGridLevelCount> cellRowEndsByGridLevelHost(
        const SpatialGridStorage& grid)
    {
        std::array<int, SpatialGridStorage::k_maximumGridLevelCount> cellRowEndsByGridLevel{};
        for (int gridLevelIndex = 0; gridLevelIndex < grid.gridLevelCount(); ++gridLevelIndex)
        {
            cellRowEndsByGridLevel[gridLevelIndex] = grid.cellRowEndHost(gridLevelIndex);
        }
        return cellRowEndsByGridLevel;
    }

    int findParticleSearchGridLevel(const SpatialGridStorage& grid, Real particleRadius)
    {
        const Real particleDiameter = 2 * particleRadius;
        int gridLevelIndex = 0;
        while (gridLevelIndex + 1 < grid.gridLevelCount() &&
               !grid.gridLevel(gridLevelIndex + 1).isFixedParticleGridLevel &&
               particleDiameter > grid.gridLevel(gridLevelIndex).maximumParticleDiameter)
        {
            ++gridLevelIndex;
        }
        return gridLevelIndex;
    }

    namespace
    {
        /// Chooses the number of contiguous search blocks, with up to four blocks per OpenMP worker.
        /// Empty input produces zero blocks. A nonempty serial search uses one block.
        int computeSearchBlockCount(int searchOwnerCount)
        {
#ifdef _OPENMP
            // Several contiguous blocks per worker let dense regions be distributed dynamically.
            const auto maxWorkerCount = static_cast<std::size_t>(omp_get_max_threads());
            return static_cast<int>(std::min<std::size_t>(searchOwnerCount, 4 * maxWorkerCount));
#else
            return searchOwnerCount > 0 ? 1 : 0;
#endif
        }

        /// Runs the search callback on disjoint half-open owner ranges and waits for all blocks.
        /// Rethrows a block exception on the calling thread after the parallel region finishes.
        /// @param searchBlock Callback taking the block index, first owner index and exclusive owner end.
        void launchSearchBlocks(
            const std::function<void(int, int, int)>& searchBlock,
            int searchOwnerCount,
            int searchBlockCount)
        {
            if (searchBlockCount == 0)
            {
                return;
            }
            std::vector<std::exception_ptr> blockExceptions(searchBlockCount);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(searchBlockCount, omp_get_max_threads())) \
    if(searchBlockCount > 1)
#endif
            for (int blockIndex = 0; blockIndex < searchBlockCount; ++blockIndex)
            {
                // The empty search returned above. Blocks partition original rows in ascending order.
                const int firstOwnerIndex = static_cast<int>(
                    static_cast<std::size_t>(searchOwnerCount) * blockIndex / searchBlockCount);
                const int ownerEndIndex = static_cast<int>(
                    static_cast<std::size_t>(searchOwnerCount) * (blockIndex + 1) / searchBlockCount);
                try
                {
                    searchBlock(blockIndex, firstOwnerIndex, ownerEndIndex);
                }
                catch (...)
                {
                    // Allocation failures must leave the OpenMP region before propagating to the caller.
                    blockExceptions[blockIndex] = std::current_exception();
                }
            }
            for (const auto& blockException : blockExceptions)
            {
                if (blockException)
                {
                    std::rethrow_exception(blockException);
                }
            }
        }

        /// Prepares one reusable vector for each owner block, keeping its previous capacity.
        /// @tparam t_row Candidate or contact record collected by the search.
        template <class t_row>
        void resetSearchBlocks(std::vector<std::vector<t_row>>& rowsByBlock, int searchBlockCount)
        {
            rowsByBlock.resize(static_cast<std::size_t>(searchBlockCount));
            for (auto& rows : rowsByBlock)
            {
                rows.clear();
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
            std::size_t rowOffset = 0;
            for (const auto& rows : rowsByBlock)
            {
                blockOffsets.push_back(rowOffset);
                rowOffset += rows.size();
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
            const int historyBeginOffset = historyOwnerIndex == 0 ? 0 :
                historyRanges.host(historyOwnerIndex - 1).endOffset();
            const int historyEndOffset = historyRanges.host(historyOwnerIndex).endOffset();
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
        void setContactPairAndGeometry(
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

        /// Locates a world query in the slave field and reads its eight corner samples on the host.
        /// @tparam t_getSignedDistanceSamples Callable returning the slave's contiguous samples on a hit.
        /// @param[out] cellFraction Fractional coordinates in the selected cell.
        /// @param[out] cornerSignedDistances Signed distances in x-fastest corner order [m].
        /// @param queryWorldPosition Center of the sphere or the master node [m].
        /// @param slavePosition Slave center at its selected world-space image [m].
        /// @param slaveOrientation Local-to-world slave orientation.
        /// @param slaveGeometry Slave field metadata.
        /// @param getSignedDistanceSamples Accesses the field after the cell has been located.
        /// @param queryRadius Broad-phase radius of the sphere or zero for a node query [m].
        /// @param useSphereContactEnvelope True for a sphere query against an infinite-mass slave.
        /// @return True when a cell is found. Both outputs remain unchanged on a miss.
        template <class t_getSignedDistanceSamples>
        bool sampleSlaveLevelSetCell(
            Vec3& cellFraction,
            Real (&cornerSignedDistances)[8],
            const Vec3& queryWorldPosition,
            const Vec3& slavePosition,
            const Quaternion& slaveOrientation,
            const LevelSetGeometry& slaveGeometry,
            const t_getSignedDistanceSamples& getSignedDistanceSamples,
            Real queryRadius,
            bool useSphereContactEnvelope = false)
        {
            const auto envelopeAxis = useSphereContactEnvelope
                ? slaveGeometry.verletEnvelopeAxis() : LevelSetVerletEnvelopeAxis::None;
            const auto* envelopeBounds = envelopeAxis != LevelSetVerletEnvelopeAxis::None
                ? &slaveGeometry.sphereContactEnvelopeBounds() : nullptr;
            int cornerNodeIndices[8];
            if (!findLevelSetContactCell(
                cornerNodeIndices, cellFraction,
                queryWorldPosition,
                slavePosition, slaveOrientation,
                slaveGeometry.gridOrigin(), slaveGeometry.gridNodeCountsPerAxis(),
                slaveGeometry.gridSpacing(), slaveGeometry.inverseGridSpacing(),
                queryRadius, slaveGeometry.searchBoundingRadius(), envelopeBounds, envelopeAxis))
            {
                return false;
            }
            const SignedDistance* signedDistanceSamples = getSignedDistanceSamples();
            for (int cornerIndex = 0; cornerIndex < 8; ++cornerIndex)
            {
                cornerSignedDistances[cornerIndex] = signedDistanceSamples[cornerNodeIndices[cornerIndex]].value();
            }
            return true;
        }

        /// Appends one sphere-related contact with its effective properties and previous spring state.
        /// @param[in,out] blockContacts Contact rows already collected by the search block.
        void appendSphereRelatedContact(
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

        /// Visits each candidate at its selected slave image. A null domain length selects the ordinary grid.
        /// @tparam t_slaveStorage Table containing the original candidate particles.
        /// @tparam t_visitCandidate Callable receiving the slave index, particle and image position.
        template <class t_slaveStorage, class t_visitCandidate>
        void visitContactCandidates(
            const SpatialGridStorage& grid,
            const t_slaveStorage& slaveParticles,
            const Vec3& masterPosition,
            const std::array<int, SpatialGridStorage::k_maximumGridLevelCount>& cellRowEndsByGridLevel,
            const t_visitCandidate& visitCandidate,
            Real searchRadius,
            int firstGridLevelIndex,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes)
        {
            if (domainLength == nullptr)
            {
                visitGridCandidates(
                    grid, masterPosition, cellRowEndsByGridLevel,
                    [&](int slaveParticleIndex)
                    {
                        const auto& slave = slaveParticles.host(slaveParticleIndex);
                        visitCandidate(slaveParticleIndex, slave, slave.position());
                    },
                    searchRadius, firstGridLevelIndex);
                return;
            }

            Real maximumSearchRadius = 0;
            for (int gridLevelIndex = firstGridLevelIndex; gridLevelIndex < grid.gridLevelCount(); ++gridLevelIndex)
            {
                maximumSearchRadius = std::max(maximumSearchRadius, grid.gridLevel(gridLevelIndex).maximumSearchRadius);
            }
            const auto& minimumBoundary = grid.minimumBoundary();
            const Vec3 foldedMasterPosition =
                wrapPeriodicPosition(masterPosition, minimumBoundary, *domainLength, *periodicAxes);
            const Real reach = searchRadius + maximumSearchRadius;
            FixedArray<int, 3> minimumSlaveImageIndex{}, maximumSlaveImageIndex{};
            computePeriodicQueryImageBounds(
                minimumSlaveImageIndex, maximumSlaveImageIndex,
                foldedMasterPosition, minimumBoundary, *domainLength, *periodicAxes, reach);
            const Real imageRoundoff = periodicQueryRoundoff(minimumBoundary, *domainLength, *periodicAxes, reach);
            for (int z = minimumSlaveImageIndex[2]; z <= maximumSlaveImageIndex[2]; ++z)
            {
                for (int y = minimumSlaveImageIndex[1]; y <= maximumSlaveImageIndex[1]; ++y)
                {
                    for (int x = minimumSlaveImageIndex[0]; x <= maximumSlaveImageIndex[0]; ++x)
                    {
                        const FixedArray<int, 3> querySlaveImageIndex{x, y, z};
                        Vec3 queryPosition = foldedMasterPosition;
                        for (int axis = 0; axis < 3; ++axis)
                        {
                            if (querySlaveImageIndex[axis] != 0)
                            {
                                queryPosition[axis] -= querySlaveImageIndex[axis] * (*domainLength)[axis];
                            }
                        }
                        const Real queryRadius = x == 0 && y == 0 && z == 0 ? searchRadius : searchRadius + imageRoundoff;
                        visitGridCandidates(
                            grid, queryPosition, cellRowEndsByGridLevel,
                            [&](int slaveParticleIndex)
                            {
                                const auto& slave = slaveParticles.host(slaveParticleIndex);
                                FixedArray<int, 3> slaveImageIndex{};
                                const Vec3 slaveImagePosition = computePeriodicSlavePosition(
                                    slaveImageIndex,
                                    masterPosition, slave.position(), minimumBoundary, *domainLength, *periodicAxes);
                                if (slaveImageIndex == querySlaveImageIndex)
                                {
                                    visitCandidate(slaveParticleIndex, slave, slaveImagePosition);
                                }
                            },
                            queryRadius, firstGridLevelIndex);
                    }
                }
            }
        }

        /// Visits each grid candidate owned by a mobile master using the physical pair ordering.
        /// @tparam t_visitCandidate Callable receiving the owned slave index, sphere and position.
        template <class t_visitCandidate>
        void visitOwnedSphereCandidates(
            const SphereStorage& spheres,
            const SpatialGridStorage& sphereGrid,
            const Sphere& masterSphere,
            const std::array<int, SpatialGridStorage::k_maximumGridLevelCount>& cellRowEndsByGridLevel,
            const t_visitCandidate& visitCandidate,
            int masterParticleIndex,
            Real searchRadius,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes)
        {
            if (masterSphere.inverseMass() == 0)
            {
                return;
            }
            const int masterGridLevelIndex = findParticleSearchGridLevel(sphereGrid, masterSphere.radius());
            visitContactCandidates(
                sphereGrid, spheres, masterSphere.position(), cellRowEndsByGridLevel,
                [&](int slaveParticleIndex, const Sphere& slaveSphere, const Vec3& slavePosition)
                {
                    if (isContactPairOwner(
                            masterParticleIndex, slaveParticleIndex, masterSphere.radius(),
                            slaveSphere.radius(), slaveSphere.inverseMass()))
                    {
                        visitCandidate(slaveParticleIndex, slaveSphere, slavePosition);
                    }
                },
                searchRadius, masterGridLevelIndex, domainLength, periodicAxes);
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
                appendSphereRelatedContact(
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
            const SpatialGridStorage& sphereGrid,
            const std::array<int, SpatialGridStorage::k_maximumGridLevelCount>& cellRowEndsByGridLevel,
            int masterParticleIndex,
            const Vec3* domainLength = nullptr,
            const FixedArray<bool, 3>* periodicAxes = nullptr)
        {
            const auto& masterSphere = spheres.host(masterParticleIndex);
            visitOwnedSphereCandidates(
                spheres, sphereGrid, masterSphere, cellRowEndsByGridLevel,
                [&](int slaveParticleIndex, const Sphere& slaveSphere, const Vec3& slavePosition)
                {
                    appendDetectedSphereSphereContact(
                        blockContacts, interactions, masterSphere, slaveSphere, slavePosition,
                        masterParticleIndex, slaveParticleIndex);
                },
                masterParticleIndex, masterSphere.radius(), domainLength, periodicAxes);
        }

        /// Returns whether any sphere, including a prescribed fixed sphere, has consumed half the skin.
        bool launchCheckSphereSphereVerletDisplacements(
            const SphereSphereVerletStorage& verletNeighbors, const SphereStorage& spheres, Real skin)
        {
            const auto& referencePositions = verletNeighbors.referencePositions();
            const Real halfSkin = 0.5 * skin;
            const Real squaredHalfSkin = halfSkin * halfSkin;
            const std::size_t sphereCount = spheres.size();
            bool mustRebuild = false;
#ifdef _OPENMP
#pragma omp parallel for reduction(|| : mustRebuild) if(sphereCount > 512)
#endif
            for (std::size_t index = 0; index < sphereCount; ++index)
            {
                mustRebuild = mustRebuild ||
                    distanceSquared(spheres.host(index).position(), referencePositions.host(index).value) >=
                        squaredHalfSkin;
            }
            return mustRebuild;
        }

        /// Rebuilds buffered host sphere candidates and snapshots all reference centers.
        /// @param[in,out] verletNeighbors Candidate storage reset for the current sphere count.
        void launchBuildSphereSphereVerletNeighbors(
            SphereSphereVerletStorage& verletNeighbors,
            const SphereStorage& spheres,
            const SpatialGridStorage& sphereGrid,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes,
            Real skin)
        {
            using SlaveSphereIndex = SphereSphereVerletStorage::SlaveSphereIndex;
            const int sphereCount = static_cast<int>(spheres.size());
            const int blockCount = computeSearchBlockCount(sphereCount);
            const auto cellRowEndsByGridLevel = cellRowEndsByGridLevelHost(sphereGrid);
            std::vector<std::vector<SlaveSphereIndex>> neighborsByBlock(blockCount);
            std::vector<NeighborRange> ranges(sphereCount);
            auto& referencePositions = verletNeighbors.referencePositions();

            launchSearchBlocks(
                [&](int blockIndex, int firstMasterParticleIndex, int masterParticleEndIndex)
                {
                    auto& blockNeighbors = neighborsByBlock[blockIndex];
                    for (int masterParticleIndex = firstMasterParticleIndex;
                         masterParticleIndex < masterParticleEndIndex; ++masterParticleIndex)
                    {
                        const auto& masterSphere = spheres.host(masterParticleIndex);
                        referencePositions.host(masterParticleIndex).value = masterSphere.position();
                        const auto firstNeighbor = blockNeighbors.size();
                        const Real bufferedMasterRadius = masterSphere.radius() + skin;
                        visitOwnedSphereCandidates(
                            spheres, sphereGrid, masterSphere, cellRowEndsByGridLevel,
                            [&](int slaveParticleIndex, const Sphere& slaveSphere, const Vec3& slavePosition)
                            {
                                // Distinct coincident spheres remain candidates until their centers separate.
                                if (hasBoundingSphereOverlap(
                                        masterSphere.position(), slavePosition,
                                        bufferedMasterRadius, slaveSphere.radius()))
                                {
                                    blockNeighbors.push_back({slaveParticleIndex});
                                }
                            },
                            masterParticleIndex, bufferedMasterRadius, domainLength, periodicAxes);
                        ranges[masterParticleIndex].setCount(static_cast<int>(blockNeighbors.size() - firstNeighbor));
                    }
                },
                sphereCount, blockCount);

            const int neighborCount = NeighborRange::computeEndOffsets(ranges);
            const auto blockOffsets = computeSearchBlockOffsets(neighborsByBlock);
            auto mergedNeighbors = prepareMergeBuffer(verletNeighbors.slaveSphereIndices(), neighborCount, blockCount);
            launchPublishSearchBlocks(
                verletNeighbors.slaveSphereIndices(), neighborsByBlock, mergedNeighbors, blockOffsets, neighborCount);
            verletNeighbors.neighborRanges().replaceRowsHost(std::move(ranges));
            verletNeighbors.markNeighborsValid();
        }

        /// Evaluates cached sphere pairs, choosing the closest slave image from their current centers.
        /// @param[in,out] blockContacts Contact rows already collected by the search block.
        void findSphereSphereVerletContacts(
            std::vector<SphereRelatedContact>& blockContacts,
            const SphereRelatedInteractionStorage& interactions,
            const SphereSphereVerletStorage& verletNeighbors,
            const SphereStorage& spheres,
            const Vec3& minimumBoundary,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes,
            int masterParticleIndex)
        {
            const auto& masterSphere = spheres.host(masterParticleIndex);
            const auto& range = verletNeighbors.neighborRanges().host(masterParticleIndex);
            const auto& slaveSphereIndices = verletNeighbors.slaveSphereIndices();
            for (int neighborIndex = range.beginOffset(); neighborIndex < range.endOffset(); ++neighborIndex)
            {
                const int slaveParticleIndex = slaveSphereIndices.host(neighborIndex).value;
                const auto& slaveSphere = spheres.host(slaveParticleIndex);
                Vec3 slavePosition = slaveSphere.position();
                if (domainLength != nullptr)
                {
                    FixedArray<int, 3> slaveImageIndex{};
                    slavePosition = computePeriodicSlavePosition(
                        slaveImageIndex, masterSphere.position(), slavePosition,
                        minimumBoundary, *domainLength, *periodicAxes);
                }
                appendDetectedSphereSphereContact(
                    blockContacts, interactions, masterSphere, slaveSphere, slavePosition,
                    masterParticleIndex, slaveParticleIndex);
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
            const SpatialGridStorage& levelSetGrid,
            const std::array<int, SpatialGridStorage::k_maximumGridLevelCount>& cellRowEndsByGridLevel,
            int masterParticleIndex,
            const Vec3* domainLength = nullptr,
            const FixedArray<bool, 3>* periodicAxes = nullptr)
        {
            const auto& masterSphere = spheres.host(masterParticleIndex);
            visitContactCandidates(
                levelSetGrid, levelSetParticles, masterSphere.position(), cellRowEndsByGridLevel,
                [&](int slaveParticleIndex, const LevelSetParticle& slaveParticle, const Vec3& slavePosition)
                {
                    const Real slaveInverseMass = slaveParticle.inverseMass();
                    if (masterSphere.inverseMass() == 0 && slaveInverseMass == 0)
                    {
                        return;
                    }
                    const auto& slaveGeometry = geometries.geometry(slaveParticle.geometryIndex());
                    Vec3 cellFraction, contactPoint, contactNormal;
                    Real cornerSignedDistances[8], overlap;
                    if (sampleSlaveLevelSetCell(
                        cellFraction, cornerSignedDistances,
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
                            cellFraction, cornerSignedDistances,
                            slaveGeometry.inverseGridSpacing(), masterSphere.radius()))
                    {
                        appendSphereRelatedContact(
                            blockContacts, interactions,
                            contactPoint, contactNormal,
                            masterParticleIndex, slaveParticleIndex,
                            overlap, masterSphere.radius(),
                            computeEffectiveMass(masterSphere.inverseMass(), slaveInverseMass));
                    }
                },
                masterSphere.radius(), 0, domainLength, periodicAxes);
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
            std::vector<NeighborRange> sphereContactRanges(masterSphereCount);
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
            interactions.contactRanges().replaceRowsHost(std::move(sphereContactRanges));
            return totalContactCount;
        }
    } // namespace

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereGrid)
    {
        const auto cellRowEndsByGridLevel = cellRowEndsByGridLevelHost(sphereGrid);
        return launchSearchSphereContacts(
            interactions,
            [&](std::vector<SphereRelatedContact>& blockContacts, int masterParticleIndex)
            {
                findSphereSphereContacts(
                    blockContacts, interactions,
                    spheres, sphereGrid, cellRowEndsByGridLevel,
                    masterParticleIndex);
            },
            spheres.size());
    }

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const SpatialGridStorage& sphereGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes)
    {
        const auto cellRowEndsByGridLevel = cellRowEndsByGridLevelHost(sphereGrid);
        return launchSearchSphereContacts(
            interactions,
            [&](std::vector<SphereRelatedContact>& blockContacts, int masterParticleIndex)
            {
                findSphereSphereContacts(
                    blockContacts, interactions,
                    spheres, sphereGrid, cellRowEndsByGridLevel,
                    masterParticleIndex, &domainLength, &periodicAxes);
            },
            spheres.size());
    }

    int launchSearchSphereSphereContacts(
        SphereRelatedInteractionStorage& interactions,
        SphereSphereVerletStorage& verletNeighbors,
        SpatialGridStorage& sphereGrid,
        const SphereStorage& spheres,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real skin)
    {
        const bool periodic = hasPeriodicAxes(periodicAxes);
        if (skin == 0)
        {
            return periodic ? launchSearchSphereSphereContacts(
                                  interactions, spheres, sphereGrid, domainLength, periodicAxes)
                            : launchSearchSphereSphereContacts(interactions, spheres, sphereGrid);
        }

        const Vec3* lengths = periodic ? &domainLength : nullptr;
        const auto* axes = periodic ? &periodicAxes : nullptr;
        if (!verletNeighbors.hasValidNeighbors() ||
            launchCheckSphereSphereVerletDisplacements(verletNeighbors, spheres, skin))
        {
            verletNeighbors.invalidateNeighbors();
            if (periodic)
            {
                launchUpdateParticleGridCellMapping(sphereGrid, spheres, domainLength, periodicAxes);
            }
            else
            {
                launchUpdateParticleGridCellMapping(sphereGrid, spheres);
            }
            launchBuildSphereSphereVerletNeighbors(verletNeighbors, spheres, sphereGrid, lengths, axes, skin);
        }
        return launchSearchSphereContacts(
            interactions,
            [&](std::vector<SphereRelatedContact>& blockContacts, int masterParticleIndex)
            {
                findSphereSphereVerletContacts(
                    blockContacts, interactions, verletNeighbors, spheres, sphereGrid.minimumBoundary(),
                    lengths, axes, masterParticleIndex);
            },
            spheres.size());
    }

    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid)
    {
        const auto cellRowEndsByGridLevel = cellRowEndsByGridLevelHost(levelSetGrid);
        return launchSearchSphereContacts(
            interactions,
            [&](std::vector<SphereRelatedContact>& blockContacts, int masterParticleIndex)
            {
                findSphereLevelSetContacts(
                    blockContacts, interactions,
                    spheres, levelSetParticles,
                    geometries,
                    levelSetGrid, cellRowEndsByGridLevel,
                    masterParticleIndex);
            },
            spheres.size());
    }

    int launchSearchSphereLevelSetContacts(
        SphereRelatedInteractionStorage& interactions,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes)
    {
        const auto cellRowEndsByGridLevel = cellRowEndsByGridLevelHost(levelSetGrid);
        return launchSearchSphereContacts(
            interactions,
            [&](std::vector<SphereRelatedContact>& blockContacts, int masterParticleIndex)
            {
                findSphereLevelSetContacts(
                    blockContacts, interactions,
                    spheres, levelSetParticles,
                    geometries,
                    levelSetGrid, cellRowEndsByGridLevel,
                    masterParticleIndex, &domainLength, &periodicAxes);
            },
            spheres.size());
    }

    namespace
    {
        /// Appends broad-phase neighbors and prepares their shared state for the current master's node queries.
        /// @param[in,out] blockNeighbors Candidate rows collected by the search block.
        /// @param levelSetParticles Read-only level-set particle table.
        /// @param geometries Read-only geometry and signed-distance tables.
        /// @param levelSetGrid Current level-set grid.
        /// @param cellRowEndsByGridLevel Exclusive occupied-cell ends of the grid levels.
        /// @param masterParticleIndex Owner of the candidate rows.
        /// @param domainLength Periodic domain lengths, or null for an ordinary search [m].
        /// @param periodicAxes Enabled periodic axes when a domain length is supplied.
        /// @param[in,out] candidates Scratch rows in candidate order, or null when only collecting the neighbors.
        /// @param skin Extra reach for cached particle candidates [m].
        void findLevelSetParticleNeighbors(
            std::vector<LevelSetParticleNeighbor>& blockNeighbors,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const SpatialGridStorage& levelSetGrid,
            const std::array<int, SpatialGridStorage::k_maximumGridLevelCount>& cellRowEndsByGridLevel,
            int masterParticleIndex,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes,
            std::vector<LevelSetContactCandidate>* candidates,
            Real skin = 0)
        {
            const auto& masterParticle = levelSetParticles.host(masterParticleIndex);
            const Vec3& masterPosition = masterParticle.position();
            const Real masterInverseMass = masterParticle.inverseMass();
            const Real masterBoundingRadius = geometries.geometry(masterParticle.geometryIndex()).boundingRadius();
            const Real masterSearchRadius = masterBoundingRadius + skin;
            const int masterGridLevelIndex = findParticleSearchGridLevel(levelSetGrid, masterBoundingRadius);
            visitContactCandidates(
                levelSetGrid, levelSetParticles, masterPosition, cellRowEndsByGridLevel,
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
                    const auto envelopeAxis = skin > 0 && slaveInverseMass == 0
                        ? slaveGeometry.verletEnvelopeAxis() : LevelSetVerletEnvelopeAxis::None;
                    const bool overlapsSlave = envelopeAxis != LevelSetVerletEnvelopeAxis::None
                        ? overlapsLevelSetVerletEnvelope(
                            masterPosition, slavePosition, slaveParticle.orientation(),
                            slaveGeometry.verletEnvelopeBounds(), envelopeAxis,
                            slaveGeometry.verletEnvelopeBoundingRadius(), masterSearchRadius)
                        : overlapsLevelSetGridBounds(
                            masterPosition, slavePosition, slaveParticle.orientation(),
                            slaveGeometry.gridOrigin(), slaveGeometry.gridNodeCountsPerAxis(),
                            slaveGeometry.gridSpacing(), masterSearchRadius);
                    if (!overlapsSlave)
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
                masterSearchRadius, masterGridLevelIndex, domainLength, periodicAxes);
        }

        /// Samples one node against one candidate and appends a hit with its restored spring.
        /// @param[in,out] blockContacts Current search block results.
        /// @param[in,out] neighbor Particle pair receiving detected and penetrating areas.
        /// @param interactions Previous history for the node.
        /// @param candidate Current slave image and distance field.
        /// @param nodeWorldPosition Current world node position [m].
        /// @param masterParticleIndex Particle owning the sampled node.
        /// @param globalSurfaceNodeIndex Owner of the preceding contact history.
        /// @param surfaceNodeArea Surface area represented by the node [m²].
        /// @return True when a contact was appended.
        inline bool appendLevelSetParticleSurfaceNodeContact(
            std::vector<LevelSetContact>& blockContacts,
            LevelSetParticleNeighbor& neighbor,
            const LevelSetInteractionStorage& interactions,
            const LevelSetContactCandidate& candidate,
            const Vec3& nodeWorldPosition,
            int masterParticleIndex,
            int globalSurfaceNodeIndex,
            Real surfaceNodeArea)
        {
            const auto& slaveGeometry = *candidate.slaveGeometry;
            const auto& slaveOrientation = *candidate.slaveOrientation;
            Vec3 cellFraction, contactPoint, contactNormal;
            Real cornerSignedDistances[8], overlap;
            if (!sampleSlaveLevelSetCell(
                cellFraction, cornerSignedDistances,
                nodeWorldPosition, candidate.slavePosition,
                slaveOrientation, slaveGeometry,
                [&]
                {
                    return candidate.signedDistanceSamples;
                },
                0) ||
                !detectLevelSetNodeContact(
                    contactPoint, contactNormal, overlap,
                    nodeWorldPosition, slaveOrientation,
                    cellFraction, cornerSignedDistances,
                    slaveGeometry.inverseGridSpacing()))
            {
                return false;
            }
            auto& contact = blockContacts.emplace_back();
            setContactPairAndGeometry(
                contact,
                contactPoint, contactNormal, overlap,
                masterParticleIndex, neighbor.neighborParticleIndex());
            contact.setGlobalSurfaceNodeIndex(globalSurfaceNodeIndex);
            contact.setArea(surfaceNodeArea);
            restoreContactHistory(contact, interactions, globalSurfaceNodeIndex);
            neighbor.setTotalContactArea(neighbor.totalContactArea() + surfaceNodeArea);
            if (overlap > 0)
            {
                neighbor.setTotalPenetratingNodeArea(neighbor.totalPenetratingNodeArea() + surfaceNodeArea);
            }
            return true;
        }

        /// Samples one master node against its prepared candidate fields and restores matching springs.
        /// @param[in,out] blockContacts Detected contacts in this search block.
        /// @param[in,out] candidateIndicesByContact Candidate index for each contact of the current master.
        /// @param[in,out] blockNeighbors Candidate records receiving detected and penetrating area sums.
        /// @param interactions Previous contact history and node owner ranges.
        /// @param candidates Prepared slave states in the current master's candidate order.
        /// @param nodeWorldPosition Master surface-node position [m].
        /// @param firstMasterNeighborRow First neighbor row of this master in the search block.
        /// @param masterParticleIndex Owner of the sampled node.
        /// @param globalSurfaceNodeIndex Owner of the contact history.
        /// @param surfaceNodeArea Area represented by the master surface node [m²].
        void detectLevelSetNodeContacts(
            std::vector<LevelSetContact>& blockContacts,
            std::vector<std::size_t>& candidateIndicesByContact,
            std::vector<LevelSetParticleNeighbor>& blockNeighbors,
            const LevelSetInteractionStorage& interactions,
            const std::vector<LevelSetContactCandidate>& candidates,
            const Vec3& nodeWorldPosition,
            std::size_t firstMasterNeighborRow,
            int masterParticleIndex,
            int globalSurfaceNodeIndex,
            Real surfaceNodeArea)
        {
            for (std::size_t candidateIndex = 0; candidateIndex < candidates.size(); ++candidateIndex)
            {
                auto& neighbor = blockNeighbors[firstMasterNeighborRow + candidateIndex];
                const auto& candidate = candidates[candidateIndex];
                if (appendLevelSetParticleSurfaceNodeContact(
                    blockContacts, neighbor,
                    interactions, candidate, nodeWorldPosition,
                    masterParticleIndex, globalSurfaceNodeIndex, surfaceNodeArea))
                {
                    candidateIndicesByContact.push_back(candidateIndex);
                }
            }
        }
    } // namespace

    /// Searches node contacts using either ordinary positions or a periodic image per particle pair.
    static int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        const Vec3* domainLength,
        const FixedArray<bool, 3>* periodicAxes)
    {
        interactions.invalidateParticleNeighborCache();
        const auto globalSurfaceNodeCount = interactions.globalSurfaceNodes().size();
        const int levelSetParticleCount = static_cast<int>(levelSetParticles.size());
        const int searchBlockCount = computeSearchBlockCount(levelSetParticleCount);
        auto& contactsByBlock = interactions.contactSearchBlocksHost();
        auto& particleNeighborsByBlock = interactions.particleNeighborSearchBlocksHost();
        resetSearchBlocks(contactsByBlock, searchBlockCount);
        resetSearchBlocks(particleNeighborsByBlock, searchBlockCount);
        std::vector<NeighborRange> particleNeighborRanges(levelSetParticleCount);
        std::vector<NeighborRange> nodeContactRanges(globalSurfaceNodeCount);

        const auto cellRowEndsByGridLevel = cellRowEndsByGridLevelHost(levelSetGrid);

        const auto& globalSurfaceNodeOffsetsByLevelSetParticle =
            interactions.globalSurfaceNodeOffsetsByLevelSetParticle();

        launchSearchBlocks(
            [&](int blockIndex, int firstMasterParticleIndex, int masterParticleEndIndex)
            {
                auto& blockContacts = contactsByBlock[blockIndex];
                auto& blockNeighbors = particleNeighborsByBlock[blockIndex];
                std::vector<LevelSetContactCandidate> candidates;
                std::vector<std::size_t> candidateIndicesByContact;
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
                        blockNeighbors,
                        levelSetParticles, geometries,
                        levelSetGrid, cellRowEndsByGridLevel,
                        masterParticleIndex, domainLength, periodicAxes, &candidates);
                    particleNeighborRanges[masterParticleIndex].setCount(
                        static_cast<int>(blockNeighbors.size() - firstMasterNeighborRow));
                    if (firstMasterNeighborRow == blockNeighbors.size())
                    {
                        continue;
                    }

                    const int masterGeometryIndex = masterParticle.geometryIndex();
                    const int geometrySurfaceNodeOffset = geometries.geometry(masterGeometryIndex).surfaceNodeOffset();
                    const auto firstMasterContactRow = blockContacts.size();
                    candidateIndicesByContact.clear();
                    for (int globalSurfaceNodeIndex = globalSurfaceNodeOffsetsByLevelSetParticle[masterParticleIndex];
                         globalSurfaceNodeIndex < globalSurfaceNodeOffsetsByLevelSetParticle[masterParticleIndex + 1];
                         ++globalSurfaceNodeIndex)
                    {
                        const auto& globalSurfaceNode = interactions.globalSurfaceNodes().host(globalSurfaceNodeIndex);
                        const int localSurfaceNodeIndex =
                            globalSurfaceNode.computeParticleSurfaceNodeIndex(geometrySurfaceNodeOffset);
                        const auto& surfaceNode = geometries.surfaceNode(masterGeometryIndex, localSurfaceNodeIndex);
                        const Vec3 nodeWorldPosition =
                            masterParticle.position() + rotateUnit(
                                masterParticle.orientation(), surfaceNode.localPosition());
                        const auto firstNodeContactRow = blockContacts.size();
                        detectLevelSetNodeContacts(
                            blockContacts, candidateIndicesByContact, blockNeighbors,
                            interactions, candidates, nodeWorldPosition,
                            firstMasterNeighborRow, masterParticleIndex, globalSurfaceNodeIndex, surfaceNode.area());
                        nodeContactRanges[globalSurfaceNodeIndex].setCount(
                            static_cast<int>(blockContacts.size() - firstNodeContactRow));
                    }

                    // Each candidate now has the complete area of its penetrating nodes.
                    for (std::size_t masterContactOffset = 0; masterContactOffset < candidateIndicesByContact.size();
                         ++masterContactOffset)
                    {
                        auto& contact = blockContacts[firstMasterContactRow + masterContactOffset];
                        const auto candidateIndex = candidateIndicesByContact[masterContactOffset];
                        const auto& neighbor = blockNeighbors[firstMasterNeighborRow + candidateIndex];
                        const Real pairEffectiveMass = candidates[candidateIndex].pairEffectiveMass;
                        const Real penetratingNodeArea = contact.overlap() > 0 ? contact.area() : 0;
                        contact.setEffectiveMass(computeLevelSetNodeEffectiveMass(
                            pairEffectiveMass, penetratingNodeArea, neighbor.totalPenetratingNodeArea()));
                    }
                }
            },
            levelSetParticleCount, searchBlockCount);

        const int totalNeighborCount = NeighborRange::computeEndOffsets(particleNeighborRanges);
        const int totalContactCount = NeighborRange::computeEndOffsets(nodeContactRanges);
        const auto neighborBlockOffsets = computeSearchBlockOffsets(particleNeighborsByBlock);
        const auto contactBlockOffsets = computeSearchBlockOffsets(contactsByBlock);
        auto mergedNeighbors = prepareMergeBuffer(
            interactions.particleNeighbors(), totalNeighborCount, searchBlockCount);
        auto mergedContacts = prepareMergeBuffer(interactions.contacts(), totalContactCount, searchBlockCount);
        launchPublishSearchBlocks(
            interactions.particleNeighbors(), particleNeighborsByBlock, mergedNeighbors, neighborBlockOffsets,
            totalNeighborCount);
        launchPublishSearchBlocks(
            interactions.contacts(), contactsByBlock, mergedContacts, contactBlockOffsets, totalContactCount);
        interactions.particleNeighborRanges().replaceRowsHost(std::move(particleNeighborRanges));
        interactions.nodeContactRanges().replaceRowsHost(std::move(nodeContactRanges));
        return totalContactCount;
    }

    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid)
    {
        return launchSearchLevelSetLevelSetContacts(
            interactions, levelSetParticles, geometries, levelSetGrid, nullptr, nullptr);
    }

    int launchSearchLevelSetLevelSetContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes)
    {
        return launchSearchLevelSetLevelSetContacts(
            interactions, levelSetParticles, geometries, levelSetGrid, &domainLength, &periodicAxes);
    }

    namespace
    {
        using LevelSetParticleSurfaceNodeNeighborIndex = LevelSetParticleSurfaceNodeNeighborStorage::Index;

        /// Returns a bound on relative motion since the selected candidate cache was built.
        Real launchComputeLevelSetParticleVerletDisplacement(
            const HostDeviceStorage<LevelSetParticleVerletReferencePose>& referencePoses,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            bool includeMasterRotation)
        {
            Real maximumMasterDisplacement = 0;
            Real maximumSlaveDisplacement = 0;
            const auto particleCount = levelSetParticles.size();
#ifdef _OPENMP
#pragma omp parallel for reduction(max : maximumMasterDisplacement, maximumSlaveDisplacement) if(particleCount > 512)
#endif
            for (std::size_t particleIndex = 0; particleIndex < particleCount; ++particleIndex)
            {
                const auto& particle = levelSetParticles.host(particleIndex);
                const auto& geometry = geometries.geometry(particle.geometryIndex());
                const auto& reference = referencePoses.host(particleIndex);
                const bool canOwnContact = particle.inverseMass() != 0;
                const auto envelopeAxis = canOwnContact
                    ? LevelSetVerletEnvelopeAxis::None : geometry.verletEnvelopeAxis();
                const Real slaveDisplacement = envelopeAxis != LevelSetVerletEnvelopeAxis::None
                    ? computeLevelSetParticleVerletEnvelopeDisplacement(
                        particle.position(), reference.position, particle.orientation(), reference.orientation,
                        envelopeAxis, geometry.verletEnvelopeBoundingRadius())
                    : computeLevelSetParticleVerletPointDisplacement(
                        particle.position(), reference.position, particle.orientation(), reference.orientation,
                        geometry.gridBoundingRadius());
                maximumSlaveDisplacement = std::max(maximumSlaveDisplacement, slaveDisplacement);
                if (canOwnContact)
                {
                    const Real masterDisplacement = includeMasterRotation
                        ? computeLevelSetParticleVerletPointDisplacement(
                            particle.position(), reference.position, particle.orientation(), reference.orientation,
                            geometry.boundingRadius())
                        : distance(particle.position(), reference.position);
                    maximumMasterDisplacement = std::max(maximumMasterDisplacement, masterDisplacement);
                }
            }
            return maximumMasterDisplacement + maximumSlaveDisplacement;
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
                auto& reference = referencePoses.host(particleIndex);
                reference.position = particle.position();
                reference.orientation = particle.orientation();
            }
        }

        /// Publishes buffered LevelSetParticle pairs in original master-row order.
        void launchBuildLevelSetParticleNeighbors(
            LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const SpatialGridStorage& levelSetGrid,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes,
            Real skin)
        {
            interactions.invalidateParticleNeighborCache();
            const int particleCount = static_cast<int>(levelSetParticles.size());
            const int blockCount = computeSearchBlockCount(particleCount);
            auto& neighborsByBlock = interactions.particleNeighborSearchBlocksHost();
            resetSearchBlocks(neighborsByBlock, blockCount);
            std::vector<NeighborRange> ranges(particleCount);
            const auto cellRowEndsByGridLevel = cellRowEndsByGridLevelHost(levelSetGrid);
            launchSearchBlocks(
                [&](int blockIndex, int firstMaster, int masterEnd)
                {
                    auto& blockNeighbors = neighborsByBlock[blockIndex];
                    for (int masterIndex = firstMaster; masterIndex < masterEnd; ++masterIndex)
                    {
                        if (levelSetParticles.host(masterIndex).inverseMass() == 0)
                        {
                            continue;
                        }
                        const auto firstNeighbor = blockNeighbors.size();
                        findLevelSetParticleNeighbors(
                            blockNeighbors, levelSetParticles, geometries, levelSetGrid, cellRowEndsByGridLevel,
                            masterIndex, domainLength, periodicAxes, nullptr, skin);
                        ranges[masterIndex].setCount(static_cast<int>(blockNeighbors.size() - firstNeighbor));
                    }
                },
                particleCount, blockCount);

            const int neighborCount = NeighborRange::computeEndOffsets(ranges);
            const auto blockOffsets = computeSearchBlockOffsets(neighborsByBlock);
            auto mergedNeighbors = prepareMergeBuffer(interactions.particleNeighbors(), neighborCount, blockCount);
            launchPublishSearchBlocks(
                interactions.particleNeighbors(), neighborsByBlock, mergedNeighbors, blockOffsets, neighborCount);
            interactions.particleNeighborRanges().replaceRowsHost(std::move(ranges));
            launchWriteLevelSetParticleVerletReferencePoses(
                interactions.particleNeighborReferencePoses(), levelSetParticles);
            interactions.markParticleNeighborCacheValid();
        }

        /// Prepares current slave data in cached pair order, using one closest image for all master nodes.
        void prepareLevelSetParticleVerletCandidates(
            std::vector<LevelSetContactCandidate>& candidates,
            const LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const LevelSetParticle& master,
            const NeighborRange& neighborRange,
            const Vec3& minimumBoundary,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes,
            bool includeSlaveVerletEnvelope = false)
        {
            candidates.clear();
            for (int neighborRow = neighborRange.beginOffset(); neighborRow < neighborRange.endOffset(); ++neighborRow)
            {
                const int slaveIndex = interactions.particleNeighbors().host(neighborRow).neighborParticleIndex();
                const auto& slave = levelSetParticles.host(slaveIndex);
                const int slaveGeometryIndex = slave.geometryIndex();
                const auto& slaveGeometry = geometries.geometry(slaveGeometryIndex);
                const Real slaveInverseMass = slave.inverseMass();
                Vec3 slavePosition = slave.position();
                if (domainLength != nullptr)
                {
                    FixedArray<int, 3> slaveImageIndex{};
                    slavePosition = computePeriodicSlavePosition(
                        slaveImageIndex, master.position(), slave.position(),
                        minimumBoundary, *domainLength, *periodicAxes);
                }
                candidates.push_back({
                    slavePosition, &slave.orientation(), &slaveGeometry,
                    geometries.signedDistanceData(slaveGeometryIndex),
                    computeEffectiveMass(master.inverseMass(), slaveInverseMass),
                    includeSlaveVerletEnvelope && slaveInverseMass == 0
                        ? slaveGeometry.verletEnvelopeAxis() : LevelSetVerletEnvelopeAxis::None});
            }
        }

        /// Returns whether this buffered node can reach the slave envelope or a potentially active grid cell.
        bool canLevelSetParticleSurfaceNodeReachContact(
            const LevelSetContactCandidate& candidate,
            const Vec3& nodeWorldPosition,
            Real skin)
        {
            const auto& geometry = *candidate.slaveGeometry;
            if (!hasBoundingSphereOverlap(
                    nodeWorldPosition, candidate.slavePosition, skin, geometry.searchBoundingRadius()))
            {
                return false;
            }
            if (candidate.slaveVerletEnvelopeAxis != LevelSetVerletEnvelopeAxis::None)
            {
                // Cache every reachable part of the envelope so that a spin may expose a different active cell.
                return overlapsLevelSetVerletEnvelope(
                    nodeWorldPosition, candidate.slavePosition, *candidate.slaveOrientation,
                    geometry.verletEnvelopeBounds(), candidate.slaveVerletEnvelopeAxis,
                    geometry.verletEnvelopeBoundingRadius(), skin);
            }
            const auto& counts = geometry.gridNodeCountsPerAxis();
            FixedArray<int, 3> lowerCell{}, upperCell{};
            if (!computeLevelSetParticleContactCellBounds(
                lowerCell, upperCell, nodeWorldPosition, candidate.slavePosition, *candidate.slaveOrientation,
                geometry.gridOrigin(), counts, geometry.gridSpacing(), geometry.inverseGridSpacing(), skin))
            {
                return false;
            }
            const int planeStride = counts[0] * counts[1];
            for (int z = lowerCell[2]; z <= upperCell[2]; ++z)
            {
                for (int y = lowerCell[1]; y <= upperCell[1]; ++y)
                {
                    const int rowOffset = z * planeStride + y * counts[0];
                    for (int x = lowerCell[0]; x <= upperCell[0]; ++x)
                    {
                        const auto* samples = candidate.signedDistanceSamples + rowOffset + x;
                        const Real distances[8]{
                            samples[0].value(), samples[1].value(),
                            samples[counts[0]].value(), samples[counts[0] + 1].value(),
                            samples[planeStride].value(), samples[planeStride + 1].value(),
                            samples[planeStride + counts[0]].value(), samples[planeStride + counts[0] + 1].value()};
                        if (canLevelSetParticleContactCellContainContact(distances))
                        {
                            return true;
                        }
                    }
                }
            }
            return false;
        }

        /// Builds a sparse surface-node cache from all buffered particle pairs in global node order.
        void launchBuildLevelSetParticleSurfaceNodeNeighbors(
            LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const Vec3& minimumBoundary,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes,
            Real skin)
        {
            interactions.invalidateSurfaceNodeNeighborCache();
            const int particleCount = static_cast<int>(levelSetParticles.size());
            const int blockCount = computeSearchBlockCount(particleCount);
            std::vector<std::vector<LevelSetParticleSurfaceNodeNeighborIndex>> nodesByBlock(blockCount);
            std::vector<std::vector<NeighborRange>> rangesByBlock(blockCount);
            std::vector<std::vector<LevelSetParticleSurfaceNodeNeighborIndex>> neighborRowsByBlock(blockCount);
            const auto& nodeOffsets = interactions.globalSurfaceNodeOffsetsByLevelSetParticle();
            launchSearchBlocks(
                [&](int blockIndex, int firstMaster, int masterEnd)
                {
                    auto& blockNodes = nodesByBlock[blockIndex];
                    auto& blockRanges = rangesByBlock[blockIndex];
                    auto& blockNeighborRows = neighborRowsByBlock[blockIndex];
                    std::vector<LevelSetContactCandidate> candidates;
                    for (int masterIndex = firstMaster; masterIndex < masterEnd; ++masterIndex)
                    {
                        const auto& range = interactions.particleNeighborRanges().host(masterIndex);
                        const int firstGlobalNode = nodeOffsets[masterIndex];
                        const int endGlobalNode = nodeOffsets[masterIndex + 1];
                        if (range.count() == 0 || firstGlobalNode == endGlobalNode)
                        {
                            continue;
                        }
                        const auto& master = levelSetParticles.host(masterIndex);
                        prepareLevelSetParticleVerletCandidates(
                            candidates, interactions, levelSetParticles, geometries, master, range,
                            minimumBoundary, domainLength, periodicAxes, true);
                        const auto* surfaceNodes = &geometries.surfaceNode(master.geometryIndex(), 0);
                        for (int globalNode = firstGlobalNode; globalNode < endGlobalNode; ++globalNode)
                        {
                            const auto& surfaceNode = surfaceNodes[globalNode - firstGlobalNode];
                            const Vec3 position =
                                master.position() + rotateUnit(master.orientation(), surfaceNode.localPosition());
                            const auto firstNeighbor = blockNeighborRows.size();
                            for (int candidateIndex = 0; candidateIndex < range.count(); ++candidateIndex)
                            {
                                if (canLevelSetParticleSurfaceNodeReachContact(
                                    candidates[candidateIndex], position, skin))
                                {
                                    blockNeighborRows.push_back({range.beginOffset() + candidateIndex});
                                }
                            }
                            const int neighborCount = static_cast<int>(blockNeighborRows.size() - firstNeighbor);
                            if (neighborCount > 0)
                            {
                                blockNodes.push_back({globalNode});
                                blockRanges.emplace_back().setCount(neighborCount);
                            }
                        }
                    }
                },
                particleCount, blockCount);

            auto& cache = interactions.surfaceNodeNeighbors();
            std::vector<NeighborRange> ranges;
            for (const auto& blockRanges : rangesByBlock)
            {
                ranges.insert(ranges.end(), blockRanges.begin(), blockRanges.end());
            }
            const int nodeCount = static_cast<int>(ranges.size());
            const int neighborCount = NeighborRange::computeEndOffsets(ranges);
            const auto nodeBlockOffsets = computeSearchBlockOffsets(nodesByBlock);
            const auto neighborBlockOffsets = computeSearchBlockOffsets(neighborRowsByBlock);
            auto mergedNodes = prepareMergeBuffer(cache.activeGlobalSurfaceNodeIndices(), nodeCount, blockCount);
            auto mergedNeighborRows = prepareMergeBuffer(cache.particleNeighborRowIndices(), neighborCount, blockCount);
            launchPublishSearchBlocks(
                cache.activeGlobalSurfaceNodeIndices(), nodesByBlock, mergedNodes, nodeBlockOffsets, nodeCount);
            launchPublishSearchBlocks(
                cache.particleNeighborRowIndices(), neighborRowsByBlock, mergedNeighborRows,
                neighborBlockOffsets, neighborCount);
            cache.nodeNeighborRanges().replaceRowsHost(std::move(ranges));
            launchWriteLevelSetParticleVerletReferencePoses(
                interactions.surfaceNodeNeighborReferencePoses(), levelSetParticles);
            interactions.markSurfaceNodeNeighborCacheValid();
        }

        /// Detects and publishes current contacts using the selected buffered candidate tables.
        int launchDetectLevelSetParticleVerletContacts(
            LevelSetInteractionStorage& interactions,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const Vec3& minimumBoundary,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes,
            bool useSurfaceNodeNeighbors)
        {
            const int particleCount = static_cast<int>(levelSetParticles.size());
            const int blockCount = computeSearchBlockCount(particleCount);
            auto& contactsByBlock = interactions.contactSearchBlocksHost();
            resetSearchBlocks(contactsByBlock, blockCount);
            std::vector<NeighborRange> nodeContactRanges(interactions.globalSurfaceNodes().size());
            const auto& nodeOffsets = interactions.globalSurfaceNodeOffsetsByLevelSetParticle();
            const auto& cache = interactions.surfaceNodeNeighbors();
            const auto& cachedNodes = cache.activeGlobalSurfaceNodeIndices();
            const auto& cachedRanges = cache.nodeNeighborRanges();
            const auto& cachedNeighborRows = cache.particleNeighborRowIndices();
            const int cachedNodeCount = static_cast<int>(cachedNodes.size());
            launchSearchBlocks(
                [&](int blockIndex, int firstMaster, int masterEnd)
                {
                    auto& blockContacts = contactsByBlock[blockIndex];
                    std::vector<LevelSetContactCandidate> candidates;
                    std::vector<int> neighborRowsByContact;
                    int cachedNodeRow = 0;
                    if (useSurfaceNodeNeighbors && cachedNodeCount > 0)
                    {
                        const auto* firstCachedNode = &cachedNodes.host(0);
                        const auto* nextCachedNode = std::lower_bound(
                            firstCachedNode, firstCachedNode + cachedNodeCount, nodeOffsets[firstMaster],
                            [](const LevelSetParticleSurfaceNodeNeighborIndex& cachedNode, int globalNode)
                            {
                                return cachedNode.value < globalNode;
                            });
                        cachedNodeRow = static_cast<int>(nextCachedNode - firstCachedNode);
                    }
                    for (int masterIndex = firstMaster; masterIndex < masterEnd; ++masterIndex)
                    {
                        const auto& range = interactions.particleNeighborRanges().host(masterIndex);
                        if (range.count() == 0)
                        {
                            continue;
                        }
                        for (int neighborRow = range.beginOffset(); neighborRow < range.endOffset(); ++neighborRow)
                        {
                            auto& neighbor = interactions.particleNeighbors().host(neighborRow);
                            neighbor.setTotalContactArea(0);
                            neighbor.setTotalPenetratingNodeArea(0);
                        }
                        const int firstGlobalNode = nodeOffsets[masterIndex];
                        const int endGlobalNode = nodeOffsets[masterIndex + 1];
                        if (firstGlobalNode == endGlobalNode ||
                            (useSurfaceNodeNeighbors &&
                             (cachedNodeRow == cachedNodeCount ||
                              cachedNodes.host(cachedNodeRow).value >= endGlobalNode)))
                        {
                            continue;
                        }
                        const auto& master = levelSetParticles.host(masterIndex);
                        prepareLevelSetParticleVerletCandidates(
                            candidates, interactions, levelSetParticles, geometries, master, range,
                            minimumBoundary, domainLength, periodicAxes);
                        const auto* surfaceNodes = &geometries.surfaceNode(master.geometryIndex(), 0);
                        const auto firstMasterContact = blockContacts.size();
                        neighborRowsByContact.clear();
                        const auto detectNode = [&](int globalNode, int rowBegin, int rowEnd)
                        {
                            const auto& surfaceNode = surfaceNodes[globalNode - firstGlobalNode];
                            const Vec3 nodeWorldPosition =
                                master.position() + rotateUnit(master.orientation(), surfaceNode.localPosition());
                            const auto firstContact = blockContacts.size();
                            for (int row = rowBegin; row < rowEnd; ++row)
                            {
                                const int neighborRow = useSurfaceNodeNeighbors
                                    ? cachedNeighborRows.host(row).value : row;
                                const auto& candidate = candidates[neighborRow - range.beginOffset()];
                                if (appendLevelSetParticleSurfaceNodeContact(
                                    blockContacts, interactions.particleNeighbors().host(neighborRow),
                                    interactions, candidate,
                                    nodeWorldPosition, masterIndex, globalNode, surfaceNode.area()))
                                {
                                    neighborRowsByContact.push_back(neighborRow);
                                }
                            }
                            nodeContactRanges[globalNode].setCount(static_cast<int>(blockContacts.size() - firstContact));
                        };
                        if (useSurfaceNodeNeighbors)
                        {
                            while (cachedNodeRow < cachedNodeCount &&
                                   cachedNodes.host(cachedNodeRow).value < endGlobalNode)
                            {
                                const auto& nodeRange = cachedRanges.host(cachedNodeRow);
                                detectNode(
                                    cachedNodes.host(cachedNodeRow).value,
                                    nodeRange.beginOffset(), nodeRange.endOffset());
                                ++cachedNodeRow;
                            }
                        }
                        else
                        {
                            for (int globalNode = firstGlobalNode; globalNode < endGlobalNode; ++globalNode)
                            {
                                detectNode(globalNode, range.beginOffset(), range.endOffset());
                            }
                        }
                        // The full set of penetrating nodes is now known for every pair of this master.
                        for (std::size_t contactOffset = 0; contactOffset < neighborRowsByContact.size(); ++contactOffset)
                        {
                            auto& contact = blockContacts[firstMasterContact + contactOffset];
                            const int neighborRow = neighborRowsByContact[contactOffset];
                            const auto& neighbor = interactions.particleNeighbors().host(neighborRow);
                            contact.setEffectiveMass(computeLevelSetNodeEffectiveMass(
                                candidates[neighborRow - range.beginOffset()].pairEffectiveMass,
                                contact.overlap() > 0 ? contact.area() : 0,
                                neighbor.totalPenetratingNodeArea()));
                        }
                    }
                },
                particleCount, blockCount);

            const int contactCount = NeighborRange::computeEndOffsets(nodeContactRanges);
            const auto blockOffsets = computeSearchBlockOffsets(contactsByBlock);
            auto mergedContacts = prepareMergeBuffer(interactions.contacts(), contactCount, blockCount);
            launchPublishSearchBlocks(
                interactions.contacts(), contactsByBlock, mergedContacts, blockOffsets, contactCount);
            interactions.nodeContactRanges().replaceRowsHost(std::move(nodeContactRanges));
            return contactCount;
        }
    } // namespace

    int launchSearchLevelSetParticleVerletContacts(
        LevelSetInteractionStorage& interactions,
        const LevelSetParticleStorage& levelSetParticles,
        const GeometryStorage& geometries,
        const SpatialGridStorage& levelSetGrid,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real particleSkin,
        Real surfaceNodeSkin)
    {
        const bool periodic = hasPeriodicAxes(periodicAxes);
        const Vec3* lengths = periodic ? &domainLength : nullptr;
        const auto* axes = periodic ? &periodicAxes : nullptr;
        if (particleSkin == 0)
        {
            return launchSearchLevelSetLevelSetContacts(
                interactions, levelSetParticles, geometries, levelSetGrid, lengths, axes);
        }
        if (!interactions.hasValidParticleNeighborCache() ||
            launchComputeLevelSetParticleVerletDisplacement(
                interactions.particleNeighborReferencePoses(), levelSetParticles, geometries, false) >= particleSkin)
        {
            launchBuildLevelSetParticleNeighbors(
                interactions, levelSetParticles, geometries, levelSetGrid, lengths, axes, particleSkin);
        }
        const bool useSurfaceNodeNeighbors = surfaceNodeSkin > 0;
        if (useSurfaceNodeNeighbors &&
            (!interactions.hasValidSurfaceNodeNeighborCache() ||
             launchComputeLevelSetParticleVerletDisplacement(
                 interactions.surfaceNodeNeighborReferencePoses(), levelSetParticles, geometries, true) >= surfaceNodeSkin))
        {
            launchBuildLevelSetParticleSurfaceNodeNeighbors(
                interactions, levelSetParticles, geometries, levelSetGrid.minimumBoundary(),
                lengths, axes, surfaceNodeSkin);
        }
        return launchDetectLevelSetParticleVerletContacts(
            interactions, levelSetParticles, geometries, levelSetGrid.minimumBoundary(),
            lengths, axes, useSurfaceNodeNeighbors);
    }
} // namespace fundem
