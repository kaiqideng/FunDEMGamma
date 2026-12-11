/// @file contactSearch.cpp
#include "contactSearch.h"

#include "execution/sharedCore/contactDetection.h"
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
            Real queryRadius)
        {
            int cornerNodeIndices[8];
            if (!findLevelSetContactCell(
                cornerNodeIndices, cellFraction,
                queryWorldPosition,
                slavePosition, slaveOrientation,
                slaveGeometry.gridOrigin(), slaveGeometry.gridNodeCountsPerAxis(),
                slaveGeometry.gridSpacing(), slaveGeometry.inverseGridSpacing(),
                queryRadius, slaveGeometry.searchBoundingRadius()))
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
            if (masterSphere.inverseMass() == 0)
            {
                return;
            }
            const int masterGridLevelIndex = findParticleSearchGridLevel(sphereGrid, masterSphere.radius());
            visitContactCandidates(
                sphereGrid, spheres, masterSphere.position(), cellRowEndsByGridLevel,
                [&](int slaveParticleIndex, const Sphere& slaveSphere, const Vec3& slavePosition)
                {
                    if (!isContactPairOwner(
                        masterParticleIndex, slaveParticleIndex,
                        masterSphere.radius(), slaveSphere.radius(),
                        slaveSphere.inverseMass()))
                    {
                        return;
                    }
                    Vec3 contactPoint, contactNormal;
                    Real overlap, effectiveRadius;
                    if (detectSphereSphereContact(
                        contactPoint, contactNormal, overlap, effectiveRadius,
                        masterSphere.position(), slavePosition,
                        masterSphere.radius(), slaveSphere.radius()))
                    {
                        appendSphereRelatedContact(
                            blockContacts, interactions,
                            contactPoint, contactNormal,
                            masterParticleIndex, slaveParticleIndex,
                            overlap, effectiveRadius,
                            computeEffectiveMass(masterSphere.inverseMass(), slaveSphere.inverseMass()));
                    }
                },
                masterSphere.radius(), masterGridLevelIndex, domainLength, periodicAxes);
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
                    if (masterSphere.inverseMass() == 0 && slaveParticle.inverseMass() == 0)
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
                        masterSphere.radius()) &&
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
                            computeEffectiveMass(masterSphere.inverseMass(), slaveParticle.inverseMass()));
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
        /// @param[in,out] candidates Empty scratch rows for this master, appended in the same candidate order.
        /// @param levelSetParticles Read-only level-set particle table.
        /// @param geometries Read-only geometry and signed-distance tables.
        /// @param levelSetGrid Current level-set grid.
        /// @param cellRowEndsByGridLevel Exclusive occupied-cell ends of the grid levels.
        /// @param masterParticleIndex Owner of the candidate rows.
        /// @param domainLength Periodic domain lengths, or null for an ordinary search [m].
        /// @param periodicAxes Enabled periodic axes when a domain length is supplied.
        void findLevelSetParticleNeighbors(
            std::vector<LevelSetParticleNeighbor>& blockNeighbors,
            std::vector<LevelSetContactCandidate>& candidates,
            const LevelSetParticleStorage& levelSetParticles,
            const GeometryStorage& geometries,
            const SpatialGridStorage& levelSetGrid,
            const std::array<int, SpatialGridStorage::k_maximumGridLevelCount>& cellRowEndsByGridLevel,
            int masterParticleIndex,
            const Vec3* domainLength,
            const FixedArray<bool, 3>* periodicAxes)
        {
            const auto& masterParticle = levelSetParticles.host(masterParticleIndex);
            const Vec3& masterPosition = masterParticle.position();
            const Real masterInverseMass = masterParticle.inverseMass();
            const Real masterBoundingRadius = geometries.geometry(masterParticle.geometryIndex()).boundingRadius();
            const int masterGridLevelIndex = findParticleSearchGridLevel(levelSetGrid, masterBoundingRadius);
            visitContactCandidates(
                levelSetGrid, levelSetParticles, masterPosition, cellRowEndsByGridLevel,
                [&](int slaveParticleIndex, const LevelSetParticle& slaveParticle, const Vec3& slavePosition)
                {
                    const int slaveGeometryIndex = slaveParticle.geometryIndex();
                    const auto& slaveGeometry = geometries.geometry(slaveGeometryIndex);
                    const Real slaveInverseMass = slaveParticle.inverseMass();
                    if (isLevelSetParticleNeighbor(
                        masterPosition, slavePosition,
                        masterParticleIndex, slaveParticleIndex,
                        masterBoundingRadius, slaveGeometry.boundingRadius(),
                        slaveGeometry.searchBoundingRadius(), slaveInverseMass))
                    {
                        blockNeighbors.emplace_back().setNeighborParticleIndex(slaveParticleIndex);
                        candidates.push_back({
                            slavePosition, &slaveParticle.orientation(), &slaveGeometry,
                            geometries.signedDistanceData(slaveGeometryIndex),
                            computeEffectiveMass(masterInverseMass, slaveInverseMass)});
                    }
                },
                masterBoundingRadius, masterGridLevelIndex, domainLength, periodicAxes);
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
                    continue;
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
                candidateIndicesByContact.push_back(candidateIndex);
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
                        blockNeighbors, candidates,
                        levelSetParticles, geometries,
                        levelSetGrid, cellRowEndsByGridLevel,
                        masterParticleIndex, domainLength, periodicAxes);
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
} // namespace fundem
