/// @file interactionStorageGpu.cu
#include "../CudaTestStream.h"
#include "geometry/storage/GeometryStorage.h"
#include "geometry/types/GeometryInput.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace
{
    using namespace fundem;

    void checkCuda(cudaError_t status)
    {
        if (status != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }

    template <class t_interactionStorage, class t_contactView>
    __global__ void markActiveContactsKernel(NeighborRangeStorage::ConstDeviceView ranges, t_contactView contacts)
    {
        const int contactIndex = threadIdx.x;
        if (contactIndex < t_interactionStorage::contactCount(ranges))
        {
            contacts.template get<Contact::NormalForceMagnitudeField>(contactIndex) += 1;
            contacts.template get<Contact::MasterParticleIndexField>(contactIndex) = contactIndex;
        }
    }

    template <class t_interactionStorage>
    bool isRangeUploadRequired(t_interactionStorage& batch, cudaStream_t stream)
    {
        try
        {
            static_cast<void>(batch.downloadContactCount(stream));
            return false;
        }
        catch (const std::logic_error&)
        {
            return true;
        }
    }

    template <class t_interactionStorage>
    bool launchCheckContactCount(
        t_interactionStorage& batch,
        NeighborRangeStorage& contactRanges,
        int activeContacts,
        cudaStream_t stream)
    {
        if (!isRangeUploadRequired(batch, stream))
        {
            return false;
        }
        contactRanges.upload(stream);
        if (batch.downloadContactCount(stream) != 0)
        {
            return false;
        }
        constexpr int k_hostEndOffset = 20;
        NeighborRange ownerRange;
        ownerRange.setEndOffset(k_hostEndOffset);
        contactRanges.add(ownerRange);
        contactRanges.add(ownerRange);
        if (!isRangeUploadRequired(batch, stream))
        {
            return false;
        }
        contactRanges.upload(stream);
        auto& contacts = batch.contacts();
        const auto launchContactCountScan = [&](int count)
        {
            contactRanges.host(0).setCount(count);
            contactRanges.upload<NeighborRange::CountField>(stream);
            NeighborRange::launchComputePrefixSumOnDevice(contactRanges, stream);
            return batch.downloadContactCount(stream);
        };

        if (launchContactCountScan(activeContacts) != activeContacts || contacts.size() != 0 ||
            contacts.device().size_ < static_cast<std::size_t>(activeContacts))
        {
            return false;
        }
        markActiveContactsKernel<t_interactionStorage><<<1, activeContacts, 0, stream>>>(contactRanges.readOnlyDevice(), contacts.device());
        checkCuda(cudaGetLastError());

        const int grownCount = activeContacts + 4;
        if (launchContactCountScan(grownCount) != grownCount || contacts.size() != 0 ||
            contacts.device().size_ < static_cast<std::size_t>(grownCount) || batch.contactCount() != k_hostEndOffset)
        {
            return false;
        }
        markActiveContactsKernel<t_interactionStorage><<<1, grownCount, 0, stream>>>(contactRanges.readOnlyDevice(), contacts.device());
        checkCuda(cudaGetLastError());

        const auto grownForces = contacts.template device<Contact::NormalForceMagnitudeField>();
        if (launchContactCountScan(1) != 1)
        {
            return false;
        }
        markActiveContactsKernel<t_interactionStorage><<<1, grownCount, 0, stream>>>(contactRanges.readOnlyDevice(), contacts.device());
        checkCuda(cudaGetLastError());
        if (launchContactCountScan(0) != 0 || contacts.size() != 0 || contacts.device().size_ != grownForces.size_ ||
            contacts.template device<Contact::NormalForceMagnitudeField>().data_ != grownForces.data_)
        {
            return false;
        }
        contacts.template download<Contact::NormalForceMagnitudeField>(stream);
        if (contacts.size() != grownForces.size_)
        {
            return false;
        }
        for (int row = 0; row < grownCount; ++row)
        {
            const int expectedForce = 1 + (row < activeContacts) + (row == 0);
            if (contacts.host(row).normalForceMagnitude() != expectedForce ||
                contacts.host(row).masterParticleIndex() != -1)
            {
                return false;
            }
        }
        const int finalCount = static_cast<int>(grownForces.size_) + 1;
        if (launchContactCountScan(finalCount) != finalCount || contacts.size() != grownForces.size_)
        {
            return false;
        }
        markActiveContactsKernel<t_interactionStorage><<<1, finalCount, 0, stream>>>(contactRanges.readOnlyDevice(), contacts.device());
        checkCuda(cudaGetLastError());
        contacts.download(stream);
        if (contacts.size() != contacts.device().size_ || contacts.host(finalCount - 1).normalForceMagnitude() != 1)
        {
            return false;
        }
        for (int row = 0; row < finalCount; ++row)
        {
            if (contacts.host(row).masterParticleIndex() != row || contacts.host(row).slaveParticleIndex() != -1)
            {
                return false;
            }
        }
        contactRanges.host(contactRanges.size() - 1).setEndOffset(-1);
        contactRanges.upload<NeighborRange::EndOffsetField>(stream);
        try
        {
            static_cast<void>(batch.downloadContactCount(stream));
            return false;
        }
        catch (const std::range_error&)
        {
            return contacts.device().size_ == static_cast<std::size_t>(finalCount);
        }
    }

    void setSprings(SphereRelatedContact& contact, Real value)
    {
        contact.setSlidingSpringDeformation({value, 0, 0});
        contact.setRollingSpringDeformation({0, value, 0});
        contact.setTorsionalSpringDeformation({0, 0, value});
    }

    void setSprings(LevelSetContact& contact, Real value)
    {
        contact.setTangentialSpringDeformation({value, -value, value});
    }

    bool hasExpectedSprings(const SphereRelatedContactHistory& history, Real value)
    {
        return history.slidingSpringDeformation() == Vec3{value, 0, 0} &&
               history.rollingSpringDeformation() == Vec3{0, value, 0} &&
               history.torsionalSpringDeformation() == Vec3{0, 0, value};
    }

    bool hasExpectedSprings(const LevelSetContactHistory& history, Real value)
    {
        return history.tangentialSpringDeformation() == Vec3{value, -value, value};
    }

    template <class t_interactionStorage>
    bool checkHistoryCapture(t_interactionStorage& batch, NeighborRangeStorage& ranges, cudaStream_t stream)
    {
        auto& contacts = batch.contacts();
        auto& histories = batch.contactHistories();
        auto& historyRanges = batch.contactHistoryRanges();
        ranges.resizeHost(4);
        ranges.host(1).setCount(2);
        ranges.host(3).setCount(1);
        ranges.upload(stream);
        NeighborRange::launchComputePrefixSumOnDevice(ranges, stream);
        contacts.resizeHost(3);
        const auto uploadContactState = [&](int firstSlave)
        {
            for (int row = 0; row < 3; ++row)
            {
                contacts.host(row).setParticleIndices(row == 2 ? 3 : 1, firstSlave + row);
                setSprings(contacts.host(row), firstSlave + row);
            }
            contacts.upload(stream);
            for (int row = 0; row < 3; ++row)
            {
                contacts.host(row) = {};
            }
        };

        // Let the device scan drive capture without a count download or a host range refresh.
        uploadContactState(7);
        batch.captureContactHistory(stream);
        if (histories.size() != 0 || ranges.host(3).endOffset() != 0)
        {
            return false;
        }
        // Current contacts may change as soon as their independent snapshot is captured.
        uploadContactState(20);
        historyRanges.download(stream);
        histories.download(stream);
        if (historyRanges.size() != 4 || historyRanges.host(0) != 0 ||
            historyRanges.host(1) != 2 || historyRanges.host(2) != 2 ||
            historyRanges.host(3) != 3 || histories.size() != 3)
        {
            return false;
        }
        for (int row = 0; row < 3; ++row)
        {
            if (histories.host(row).slaveParticleIndex() != 7 + row || !hasExpectedSprings(histories.host(row), 7 + row))
            {
                return false;
            }
        }

        ranges.host(1).setCount(1);
        ranges.host(3).setCount(0);
        ranges.upload<NeighborRange::CountField>(stream);
        NeighborRange::launchComputePrefixSumOnDevice(ranges, stream);
        batch.captureContactHistory(stream);
        if (histories.size() != 3 || histories.device().size_ != 3 || histories.host(0).slaveParticleIndex() != 7 ||
            historyRanges.host(3) != 3)
        {
            return false;
        }
        historyRanges.download(stream);
        histories.downloadPrefix(historyRanges.host(3), stream);
        if (histories.size() != 1 || histories.host(0).slaveParticleIndex() != 20 || !hasExpectedSprings(histories.host(0), 20) ||
            historyRanges.host(0) != 0 || historyRanges.host(1) != 1 ||
            historyRanges.host(2) != 1 || historyRanges.host(3) != 1)
        {
            return false;
        }

        ranges.host(1).setCount(0);
        ranges.upload<NeighborRange::CountField>(stream);
        NeighborRange::launchComputePrefixSumOnDevice(ranges, stream);
        batch.captureContactHistory(stream);
        if (histories.size() != 1 || histories.device().size_ != 3)
        {
            return false;
        }
        historyRanges.download(stream);
        histories.downloadPrefix(historyRanges.host(3), stream);
        if (histories.size() != 0 || historyRanges.size() != 4)
        {
            return false;
        }
        for (std::size_t owner = 0; owner < historyRanges.size(); ++owner)
        {
            if (historyRanges.host(owner) != 0)
            {
                return false;
            }
        }
        ranges.host(3).setEndOffset(4);
        ranges.upload<NeighborRange::EndOffsetField>(stream);
        if (batch.downloadContactCount(stream) != 4)
        {
            return false;
        }
        // A truncated source cannot be copied. The asynchronous snapshot reports the
        // same invalid-prefix sentinel as the scan, checked at the next explicit download.
        contacts.resizeRowsDevice(3, stream);
        batch.captureContactHistory(stream);
        historyRanges.download(stream);
        if (historyRanges.host(3) != -1 || contacts.device().size_ != 3)
        {
            return false;
        }
        try
        {
            histories.downloadPrefix(historyRanges.host(3), stream);
            return false;
        }
        catch (const std::out_of_range&)
        {
            if (histories.size() != 0)
            {
                return false;
            }
        }

        ranges.resizeHost(0);
        ranges.upload(stream);
        if (batch.downloadContactCount(stream) != 0)
        {
            return false;
        }
        batch.captureContactHistory(stream);
        if (historyRanges.device().size_ != 0 || historyRanges.size() != 4)
        {
            return false;
        }
        historyRanges.download(stream);
        return historyRanges.size() == 0;
    }

    __global__ void updateSphereStateKernel(
        NeighborRangeStorage::DeviceView ranges,
        SphereRelatedContactStorage::DeviceView contacts,
        BondStorage::DeviceView bonds)
    {
        ranges.get<NeighborRange::CountField>(0) = 1;
        contacts.get<SphereRelatedContact::SlidingSpringDeformationField>(0) = Vec3::unitY();
        contacts.get<Contact::NormalForceMagnitudeField>(1) = 19;
        bonds.get<Bond::DamageFactorField>(0) = 0.75;
    }

    template <class t_operation>
    bool rejectsInvalidRanges(const t_operation& operation)
    {
        try
        {
            operation();
            return false;
        }
        catch (const std::invalid_argument&)
        {
            return true;
        }
    }

    int readIntDevice(const int* value, cudaStream_t stream)
    {
        int result{};
        checkCuda(cudaMemcpyAsync(&result, value, sizeof(result), cudaMemcpyDeviceToHost, stream));
        checkCuda(cudaStreamSynchronize(stream));
        return result;
    }

    bool launchCheckSphereBuildAndUpload(cudaStream_t stream)
    {
        SphereStorage spheres(2);
        SphereRelatedInteractionStorage batch;
        batch.build(spheres);
        if (batch.contactRanges().size() != 2 || batch.contactHistoryRanges().size() != 2 ||
            batch.contactHistoryRanges().host(0) != 0 || batch.contactHistoryRanges().host(1) != 0 ||
            !isRangeUploadRequired(batch, stream))
        {
            return false;
        }
        batch.upload(stream);
        if (batch.contactRanges().size() != 2 || batch.contactRanges().device().size_ != 2 ||
            batch.contactHistoryRanges().size() != 2 || batch.contactHistoryRanges().device().size_ != 2 ||
            batch.contacts().device().size_ != 0 || batch.contactHistories().device().size_ != 0 ||
            batch.bonds().device().size_ != 0)
        {
            return false;
        }
        batch.build(spheres);
        batch.contactHistoryRanges().resizeRowsDevice(3, stream);
        if (!rejectsInvalidRanges([&]
                {
                    batch.upload(stream);
                }) ||
            batch.contactHistoryRanges().device().size_ != 3 || batch.contactHistoryRanges().size() != 2)
        {
            return false;
        }
        batch.contactHistoryRanges().resizeRowsDevice(2, stream);
        batch.upload(stream);

        SphereRelatedContact active;
        active.setParticleIndices(0, 1);
        batch.contacts().add(active);
        batch.contacts().add({});
        Bond bond;
        bond.setParticlePair(spheres, {}, Vec3::unitX(), 0, 1);
        bond.setBondMaterialIndexAndCrossSectionArea(BondMaterial{}, 0, 0);
        batch.bonds().add(bond);
        batch.upload(stream);
        updateSphereStateKernel<<<1, 1, 0, stream>>>(batch.contactRanges().device(), batch.contacts().device(),
                                               batch.bonds().device());
        checkCuda(cudaGetLastError());
        NeighborRange::launchComputePrefixSumOnDevice(batch.contactRanges(), stream);
        if (batch.downloadContactCount(stream) != 1)
        {
            return false;
        }
        batch.captureContactHistory(stream);

        auto& ranges = batch.contactRanges();
        auto& historyRanges = batch.contactHistoryRanges();
        const auto buildRanges = [&]
        {
            batch.build(spheres);
        };
        const auto uploadRanges = [&]
        {
            batch.upload(stream);
        };
        batch.download(stream);
        if (batch.contacts().size() != 1 || batch.contactHistories().size() != 1 ||
            batch.contacts().deviceRowCount() != 2 || batch.contactHistories().deviceRowCount() != 2)
        {
            return false;
        }
        // Direct table reads can still inspect the retained row outside the active prefix.
        batch.contacts().download(stream);
        if (batch.contacts().host(1).normalForceMagnitude() != 19 || batch.bonds().host(0).damageFactor() != 0.75 ||
            batch.contactHistories().host(0).slidingSpringDeformation() != Vec3::unitY())
        {
            return false;
        }

        batch.contacts().host(1).setNormalForceMagnitude(23);
        batch.bonds().host(0).setBondMaterialIndexAndCrossSectionArea(BondMaterial{}, 1, 0);
        batch.contactHistories().host(0).setRollingSpringDeformation(Vec3::unitX());
        batch.contacts().ensureRowsDevice(3, stream);
        const auto* countData = ranges.device<NeighborRange::CountField>().data_;
        const auto* historyEndData = historyRanges.device().data_;
        ranges.host(0).setCount(2);
        if (!rejectsInvalidRanges(uploadRanges) || ranges.host(0).count() != 2 || readIntDevice(countData, stream) != 1 ||
            ranges.size() != 2 || historyRanges.size() != 2)
        {
            return false;
        }
        ranges.upload<NeighborRange::CountField>(stream);
        ranges.host(0).setEndOffset(2);
        ranges.host(1).setEndOffset(2);
        if (!rejectsInvalidRanges(uploadRanges) || batch.contactCount() != 2 || batch.downloadContactCount(stream) != 1)
        {
            return false;
        }
        ranges.upload<NeighborRange::EndOffsetField>(stream);
        historyRanges.host(0) = 2;
        historyRanges.host(1) = 2;
        if (!rejectsInvalidRanges(uploadRanges) || historyRanges.host(0) != 2 ||
            readIntDevice(historyEndData, stream) != 1 || batch.downloadContactCount(stream) != 2 ||
            batch.contacts().device().size_ != 3 || batch.contacts().hasMatchingCommonRows(stream) ||
            batch.bonds().hasMatchingCommonRows(stream) || batch.contactHistories().hasMatchingCommonRows(stream))
        {
            return false;
        }
        historyRanges.upload(stream);
        batch.build(spheres);
        batch.upload(stream);
        if (ranges.device<NeighborRange::CountField>().data_ != countData ||
            historyRanges.device().data_ != historyEndData ||
            ranges.host(0).count() != 2 || historyRanges.host(0) != 2 ||
            batch.contactCount() != 2 || batch.downloadContactCount(stream) != 2 ||
            batch.contacts().device().size_ != 2 || !batch.contacts().hasMatchingCommonRows(stream) ||
            !batch.bonds().hasMatchingCommonRows(stream) || !batch.contactHistories().hasMatchingCommonRows(stream))
        {
            return false;
        }
        ranges.download(stream);
        historyRanges.download(stream);
        if (ranges.host(0).count() != 2 || ranges.host(0).endOffset() != 2 ||
            historyRanges.host(0) != 2 || historyRanges.host(1) != 2)
        {
            return false;
        }

        ranges.host(0).setCount(1);
        ranges.host(0).setEndOffset(1);
        ranges.host(1).setEndOffset(1);
        ranges.upload(stream);
        spheres.resizeHost(spheres.size() + 1);
        historyRanges.host(0) = 1;
        batch.build(spheres);
        if (ranges.size() != 3 || historyRanges.size() != 3 || !isRangeUploadRequired(batch, stream) ||
            !rejectsInvalidRanges(uploadRanges) || !isRangeUploadRequired(batch, stream) ||
            !ranges.hasMatchingCommonRows(stream) || historyRanges.hasMatchingCommonRows(stream))
        {
            return false;
        }
        // Restore the common host prefix and retry the pending upload with the already-grown ranges.
        historyRanges.host(0) = 2;
        batch.build(spheres);
        batch.upload(stream);
        if (ranges.size() != 3 || ranges.device().size_ != 3 || ranges.host(0).count() != 1 ||
            ranges.host(1).endOffset() != 1 || ranges.host(2).count() != 0 || ranges.host(2).endOffset() != 1 ||
            historyRanges.size() != 3 || historyRanges.device().size_ != 3 || historyRanges.host(2) != 0)
        {
            return false;
        }
        ranges.download(stream);
        historyRanges.download(stream);
        if (ranges.host(0).count() != 1 || ranges.host(0).endOffset() != 1 || ranges.host(1).endOffset() != 1 ||
            ranges.host(2).count() != 0 || ranges.host(2).endOffset() != 1 || historyRanges.host(0) != 2 ||
            historyRanges.host(1) != 2 || historyRanges.host(2) != 0)
        {
            return false;
        }
        // Only the first contact is active even though two device rows remain available.
        batch.captureContactHistory(stream);
        historyRanges.download(stream);
        if (historyRanges.host(0) != 1 || historyRanges.host(1) != 1 ||
            historyRanges.host(2) != 1 || batch.contactHistories().deviceRowCount() != 2)
        {
            return false;
        }

        ranges.host(2).setCount(1);
        ranges.host(2).setEndOffset(2);
        ranges.upload(stream);
        spheres.removeAt(2);

        // The contact table alone is too long. A shorter history table must stay as prepared.
        historyRanges.resizeRows(1, stream);
        if (!rejectsInvalidRanges(buildRanges) || ranges.size() != 3 || ranges.host(2).count() != 1 ||
            ranges.host(2).endOffset() != 2 || batch.downloadContactCount(stream) != 2 ||
            historyRanges.size() != 1 || historyRanges.device().size_ != 1)
        {
            return false;
        }

        // Reverse the mismatch to check that the current table does not grow before rejection.
        ranges.resizeRows(1, stream);
        historyRanges.resizeRows(3, stream);
        historyRanges.host(2) = 19;
        historyRanges.upload(stream);
        if (!rejectsInvalidRanges(buildRanges) || ranges.size() != 1 || ranges.device().size_ != 1 ||
            ranges.host(0).count() != 1 || batch.downloadContactCount(stream) != 1 ||
            historyRanges.size() != 3 || historyRanges.host(2) != 19)
        {
            return false;
        }
        historyRanges.resizeRows(2, stream);
        historyRanges.resizeRowsDevice(3, stream);
        if (!rejectsInvalidRanges(buildRanges) || ranges.size() != 1 || ranges.device().size_ != 1 ||
            historyRanges.size() != 2 || historyRanges.device().size_ != 3 ||
            readIntDevice(historyRanges.device().data_ + 2, stream) != 0)
        {
            return false;
        }

        historyRanges.resizeRowsDevice(2, stream);
        batch.build(spheres);
        batch.upload(stream);
        if (ranges.size() != 2 || ranges.device().size_ != 2 || ranges.host(0).count() != 1 ||
            ranges.host(1).count() != 0 || ranges.host(1).endOffset() != 1 || batch.downloadContactCount(stream) != 1)
        {
            return false;
        }
        batch.captureContactHistory(stream);
        batch.download(stream);
        if (batch.contactCount() != 1 || historyRanges.host(1) != 1 ||
            batch.contactHistories().size() != 1 || batch.contactHistories().host(0).slaveParticleIndex() != 1 ||
            batch.contactHistories().host(0).slidingSpringDeformation() != Vec3::unitY() ||
            batch.contacts().size() != 1 || batch.bonds().host(0).damageFactor() != 0.75)
        {
            return false;
        }
        batch.contacts().download(stream);
        if (batch.contacts().host(1).normalForceMagnitude() != 23)
        {
            return false;
        }

        spheres.resizeHost(0);
        ranges.resizeRows(0, stream);
        historyRanges.resizeRows(0, stream);
        batch.build(spheres);
        batch.upload(stream);
        batch.captureContactHistory(stream);
        batch.download(stream);
        return ranges.size() == 0 && ranges.device().size_ == 0 && historyRanges.device().size_ == 0 &&
               batch.contactHistories().size() == 0 && batch.contactCount() == 0 && batch.downloadContactCount(stream) == 0;
    }

    __global__ void updateMixedContactKernel(
        SphereRelatedContactStorage::ConstDeviceView sphereContacts,
        SphereRelatedContactStorage::DeviceView mixedContacts)
    {
        const int sphereSlaveIndex = sphereContacts.get<Contact::SlaveParticleIndexField>(0);
        if (mixedContacts.get<Contact::SlaveParticleIndexField>(0) == sphereSlaveIndex)
        {
            mixedContacts.get<Contact::OverlapField>(0) += sphereContacts.get<Contact::OverlapField>(0);
        }
    }

    bool launchCheckSphereBatches(cudaStream_t stream)
    {
        SphereRelatedInteractionStorage spherePairs;
        SphereRelatedInteractionStorage mixedPairs;
        SphereRelatedContact contact;
        contact.setParticleIndices(0, 1);
        contact.setOverlap(0.25);
        spherePairs.contacts().add(contact);
        contact.setOverlap(0.5);
        mixedPairs.contacts().add(contact);
        spherePairs.contacts().upload(stream);
        mixedPairs.contacts().upload(stream);

        updateMixedContactKernel<<<1, 1, 0, stream>>>(spherePairs.contacts().readOnlyDevice(), mixedPairs.contacts().device());
        checkCuda(cudaGetLastError());
        checkCuda(cudaStreamSynchronize(stream));
        spherePairs.contacts().add(contact);
        spherePairs.contacts().upload(stream);
        spherePairs.contacts().download<Contact::OverlapField>(stream);
        mixedPairs.contacts().download<Contact::OverlapField>(stream);
        return spherePairs.contacts().size() == 2 && mixedPairs.contacts().size() == 1 &&
               spherePairs.contacts().host(0).overlap() == 0.25 && mixedPairs.contacts().host(0).overlap() == 0.75;
    }

    __global__ void accumulateNodeAreaKernel(
        GlobalSurfaceNodeStorage::ConstDeviceView nodes,
        NeighborRangeStorage::ConstDeviceView nodeContactRanges,
        NeighborRangeStorage::ConstDeviceView particleNeighborRanges,
        LevelSetContactStorage::ConstDeviceView contacts,
        LevelSetParticleNeighborStorage::DeviceView neighbors)
    {
        const int globalSurfaceNodeIndex = threadIdx.x;
        if (nodeContactRanges.get<NeighborRange::CountField>(globalSurfaceNodeIndex) == 0)
        {
            return;
        }
        const int ownerIndex = nodes.get<GlobalSurfaceNode::OwnerParticleIndexField>(globalSurfaceNodeIndex);
        if (particleNeighborRanges.get<NeighborRange::CountField>(ownerIndex) == 0)
        {
            return;
        }
        const int contactIndex = nodeContactRanges.get<NeighborRange::EndOffsetField>(globalSurfaceNodeIndex) - 1;
        const int neighborIndex = particleNeighborRanges.get<NeighborRange::EndOffsetField>(ownerIndex) - 1;
        if (contacts.get<LevelSetContact::GlobalSurfaceNodeIndexField>(contactIndex) == globalSurfaceNodeIndex &&
            contacts.get<Contact::MasterParticleIndexField>(contactIndex) == ownerIndex &&
            contacts.get<Contact::SlaveParticleIndexField>(contactIndex) ==
                neighbors.get<LevelSetParticleNeighbor::NeighborParticleIndexField>(neighborIndex))
        {
            atomicAdd(&neighbors.get<LevelSetParticleNeighbor::TotalContactAreaField>(neighborIndex),
                      contacts.get<LevelSetContact::AreaField>(contactIndex));
        }
    }

    bool launchCheckLevelSetRanges(cudaStream_t stream)
    {
        GeometryInput shape;
        shape.setGrid({}, {2, 2, 2}, 1);
        shape.setSignedDistances(std::vector<Real>(8));
        SurfaceNode node;
        node.setArea(1);
        GeometryStorage geometries;
        shape.setSurfaceNodes({node});
        const int oneNodeShape = geometries.add(shape);
        shape.setSurfaceNodes({node, node});
        const int shapeIndex = geometries.add(shape);
        const int alternateShapeIndex = geometries.add(shape);
        LevelSetParticleStorage particles(2);
        particles.host<LevelSetParticle::GeometryIndexField>(0) = shapeIndex;
        particles.host<LevelSetParticle::GeometryIndexField>(1) = shapeIndex;

        particles.upload(stream);
        // The second particle's device shape differs from its authoritative host selection.
        int* deviceGeometryIndices = particles.device<LevelSetParticle::GeometryIndexField>().data_;
        checkCuda(cudaMemcpyAsync(deviceGeometryIndices + 1, &oneNodeShape, sizeof(oneNodeShape),
                                  cudaMemcpyHostToDevice, stream));
        LevelSetInteractionStorage pairs;
        pairs.build(particles, geometries);
        auto& nodes = pairs.globalSurfaceNodes();
        const auto mappingMatchesShapes = [&](int secondGeometryIndex)
        {
            if (nodes.size() != 4)
            {
                return false;
            }
            for (int row = 0; row < 4; ++row)
            {
                const int geometryIndex = row < 2 ? shapeIndex : secondGeometryIndex;
                const int firstNode = geometries.geometry(geometryIndex).surfaceNodeOffset();
                if (nodes.host(row).ownerParticleIndex() != row / 2 ||
                    nodes.host(row).geometrySurfaceNodeIndex() != firstNode + row % 2)
                {
                    return false;
                }
            }
            return true;
        };
        for (std::size_t globalSurfaceNodeIndex = 0; globalSurfaceNodeIndex < pairs.contactHistoryRanges().size();
             ++globalSurfaceNodeIndex)
        {
            if (pairs.contactHistoryRanges().host(globalSurfaceNodeIndex) != 0)
            {
                return false;
            }
        }
        if (!mappingMatchesShapes(shapeIndex) || !isRangeUploadRequired(pairs, stream))
        {
            return false;
        }
        pairs.particleNeighborRanges().host(1).setCount(1);
        pairs.nodeContactRanges().host(3).setCount(1);
        pairs.nodeContactRanges().host(3).setEndOffset(1);
        LevelSetContact contact;
        contact.setParticleIndices(1, 0);
        contact.setGlobalSurfaceNodeIndex(3);
        contact.setArea(0.5);
        contact.setTangentialSpringDeformation(Vec3::unitZ());
        pairs.contacts().add(contact);
        LevelSetParticleNeighbor neighbor;
        neighbor.setNeighborParticleIndex(0);
        pairs.particleNeighbors().add(neighbor);
        Bond bond;
        bond.setParticlePair(particles, {}, Vec3::unitX(), 0, 1);
        bond.setBondMaterialIndexAndCrossSectionArea(BondMaterial{}, 0, 0);
        pairs.bonds().add(bond);
        pairs.upload(stream);
        if (nodes.device().size_ != 4 || pairs.nodeContactRanges().device().size_ != 4 ||
            pairs.particleNeighborRanges().device().size_ != 2 || pairs.contactHistoryRanges().device().size_ != 4 ||
            pairs.contacts().device().size_ != 1 || pairs.contactHistories().device().size_ != 0 ||
            pairs.bonds().device().size_ != 1 || pairs.particleNeighbors().device().size_ != 1)
        {
            return false;
        }
        pairs.captureContactHistory(stream);
        if (pairs.contactHistories().device().size_ != 1)
        {
            return false;
        }
        nodes.download(stream);
        if (!mappingMatchesShapes(shapeIndex))
        {
            return false;
        }
        NeighborRange::launchComputePrefixSumOnDevice(pairs.particleNeighborRanges(), stream);
        NeighborRange::launchComputePrefixSumOnDevice(pairs.nodeContactRanges(), stream);
        if (pairs.globalSurfaceNodes().device().size_ != 4 || pairs.downloadContactCount(stream) != 1)
        {
            return false;
        }
        accumulateNodeAreaKernel<<<1, 4, 0, stream>>>(
            pairs.globalSurfaceNodes().readOnlyDevice(), pairs.nodeContactRanges().readOnlyDevice(),
            pairs.particleNeighborRanges().readOnlyDevice(), pairs.contacts().readOnlyDevice(),
            pairs.particleNeighbors().device());
        checkCuda(cudaGetLastError());
        pairs.captureContactHistory(stream);

        auto& nodeRanges = pairs.nodeContactRanges();
        auto& neighborRanges = pairs.particleNeighborRanges();
        auto& historyRanges = pairs.contactHistoryRanges();
        const auto buildRanges = [&]
        {
            pairs.build(particles, geometries);
        };
        const auto uploadRanges = [&]
        {
            pairs.upload(stream);
        };
        const auto isAlternateMappingPending = [&]
        {
            return mappingMatchesShapes(alternateShapeIndex) && !nodes.hasMatchingCommonRows(stream);
        };
        // Replace host-only copies to verify these tables are also restored by the batch download.
        nodes.host(3) = {};
        pairs.contacts().host(0) = {};
        pairs.bonds().host(0) = {};
        pairs.download(stream);
        if (!mappingMatchesShapes(shapeIndex) || pairs.contactCount() != 1 || neighborRanges.host(1).endOffset() != 1 ||
            historyRanges.host(3) != 1 || pairs.contactHistories().size() != 1 ||
            pairs.contactHistories().host(0).tangentialSpringDeformation() != Vec3::unitZ() ||
            pairs.contacts().host(0).globalSurfaceNodeIndex() != 3 || pairs.bonds().host(0).bondMaterialIndex() != 0 ||
            pairs.particleNeighbors().host(0).totalContactArea() != 0.5)
        {
            return false;
        }
        // The replacement shape has the same number of nodes but a different geometry offset.
        particles.host<LevelSetParticle::GeometryIndexField>(1) = alternateShapeIndex;
        neighborRanges.host(1).setCount(6);
        const auto* previousMapping = &nodes.host(0);
        pairs.build(particles, geometries);
        if (&nodes.host(0) != previousMapping || nodes.deviceRowCount() != 0 ||
            !isAlternateMappingPending() || !rejectsInvalidRanges(uploadRanges) || !isAlternateMappingPending() ||
            neighborRanges.host(1).count() != 6 ||
            readIntDevice(neighborRanges.device<NeighborRange::CountField>().data_ + 1, stream) != 1)
        {
            return false;
        }
        neighborRanges.download<NeighborRange::CountField>(stream);

        nodeRanges.host(3).setEndOffset(4);
        if (!rejectsInvalidRanges(uploadRanges) || !isAlternateMappingPending() ||
            pairs.contactCount() != 4 || pairs.downloadContactCount(stream) != 1)
        {
            return false;
        }
        nodeRanges.download<NeighborRange::EndOffsetField>(stream);

        pairs.contactHistories().host(0).setTangentialSpringDeformation(Vec3::unitX());
        pairs.particleNeighbors().host(0).setTotalContactArea(0.75);
        pairs.particleNeighbors().ensureRowsDevice(2, stream);
        historyRanges.host(3) = 5;
        if (!rejectsInvalidRanges(uploadRanges) || !isAlternateMappingPending() || historyRanges.host(3) != 5 ||
            readIntDevice(historyRanges.device().data_ + 3, stream) != 1 ||
            pairs.particleNeighbors().device().size_ != 2 || pairs.particleNeighbors().hasMatchingCommonRows(stream) ||
            pairs.contactHistories().hasMatchingCommonRows(stream))
        {
            return false;
        }
        historyRanges.download(stream);
        pairs.upload(stream);
        const auto isAlternateMappingUploaded = [&]
        {
            return nodes.device().size_ == 4 && mappingMatchesShapes(alternateShapeIndex) &&
                   nodes.hasMatchingCommonRows(stream);
        };
        if (!isAlternateMappingUploaded() || pairs.particleNeighbors().device().size_ != 1 ||
            !pairs.particleNeighbors().hasMatchingCommonRows(stream) || !pairs.contactHistories().hasMatchingCommonRows(stream))
        {
            return false;
        }

        particles.host<LevelSetParticle::GeometryIndexField>(1) = -1;
        try
        {
            pairs.build(particles, geometries);
            return false;
        }
        catch (const std::out_of_range&)
        {
            if (!isAlternateMappingUploaded() || pairs.downloadContactCount(stream) != 1 ||
                nodeRanges.device().size_ != 4)
            {
                return false;
            }
        }
        particles.host<LevelSetParticle::GeometryIndexField>(1) = oneNodeShape;

        // Changing geometry removes one node. Check the two node-indexed tables independently.
        historyRanges.resizeRows(2, stream);
        nodeRanges.host(0).setCount(2);
        nodeRanges.host(0).setEndOffset(2);
        nodeRanges.upload(stream);
        historyRanges.host(0) = 3;
        historyRanges.upload(stream);
        if (!rejectsInvalidRanges(buildRanges) || !isAlternateMappingUploaded() || pairs.downloadContactCount(stream) != 1 ||
            historyRanges.size() != 2 || historyRanges.device().size_ != 2 || neighborRanges.host(1).count() != 1)
        {
            return false;
        }
        nodeRanges.resizeRows(2, stream);
        historyRanges.resizeRows(4, stream);
        historyRanges.host(3) = 17;
        historyRanges.upload(stream);
        if (!rejectsInvalidRanges(buildRanges) || !isAlternateMappingUploaded() || nodeRanges.size() != 2 ||
            nodeRanges.device().size_ != 2 || historyRanges.host(3) != 17)
        {
            return false;
        }

        historyRanges.resizeRows(3, stream);
        pairs.build(particles, geometries);
        pairs.upload(stream);
        if (nodes.size() != 3 || nodes.device().size_ != 3 || nodes.host(2).ownerParticleIndex() != 1 ||
            nodes.host(2).geometrySurfaceNodeIndex() != 0 || nodeRanges.size() != 3 || nodeRanges.device().size_ != 3 ||
            nodeRanges.host(2).count() != 0 || historyRanges.size() != 3 || pairs.downloadContactCount(stream) != 0 ||
            neighborRanges.host(1).count() != 1)
        {
            return false;
        }
        nodes.download(stream);
        pairs.contactHistories().download(stream);
        pairs.particleNeighbors().download<LevelSetParticleNeighbor::TotalContactAreaField>(stream);
        if (nodes.host(2).ownerParticleIndex() != 1 || nodes.host(2).geometrySurfaceNodeIndex() != 0 ||
            pairs.contactHistories().host(0).tangentialSpringDeformation() != Vec3::unitX() ||
            pairs.particleNeighbors().host(0).totalContactArea() != 0.75)
        {
            return false;
        }
        neighborRanges.download(stream);
        nodeRanges.download(stream);
        historyRanges.download(stream);
        if (neighborRanges.host(1).count() != 1 || nodeRanges.host(0).count() != 2 ||
            nodeRanges.host(0).endOffset() != 2 || nodeRanges.host(2).count() != 0 ||
            historyRanges.host(0) != 3)
        {
            return false;
        }

        // Only the particle-indexed table remains oversized after the caller removes a particle.
        particles.removeAt(1);
        nodeRanges.resizeRows(1, stream);
        historyRanges.resizeRows(1, stream);
        if (!rejectsInvalidRanges(buildRanges) || nodes.size() != 3 || nodes.device().size_ != 3 ||
            nodes.host(2).ownerParticleIndex() != 1 || nodes.host(2).geometrySurfaceNodeIndex() != 0 ||
            nodeRanges.size() != 1 || nodeRanges.device().size_ != 1 || historyRanges.size() != 1 ||
            historyRanges.device().size_ != 1 || neighborRanges.size() != 2 || neighborRanges.device().size_ != 2)
        {
            return false;
        }
        neighborRanges.resizeRows(1, stream);
        pairs.build(particles, geometries);
        pairs.upload(stream);
        nodes.download(stream);
        nodeRanges.download(stream);
        historyRanges.download(stream);
        return nodes.size() == 2 && nodes.host(0).ownerParticleIndex() == 0 &&
               nodes.host(1).ownerParticleIndex() == 0 && nodes.host(0).geometrySurfaceNodeIndex() == 1 &&
               nodes.host(1).geometrySurfaceNodeIndex() == 2 && nodeRanges.size() == 2 &&
               nodeRanges.device().size_ == 2 && historyRanges.size() == 2 && historyRanges.device().size_ == 2 &&
               nodeRanges.host(1).count() == 0 && nodeRanges.host(1).endOffset() == 2 &&
               historyRanges.host(0) == 3 && historyRanges.host(1) == 0 &&
               neighborRanges.size() == 1 && neighborRanges.device().size_ == 1;
    }
}

int main()
{
    using namespace fundem;
    fundem::test::CudaTestStream testStream;
    cudaStream_t stream = testStream.get();
    SphereRelatedInteractionStorage spherePairs;
    LevelSetInteractionStorage levelSetPairs;
    NeighborRange candidateRange;
    candidateRange.setCount(6);
    candidateRange.setEndOffset(6);
    levelSetPairs.particleNeighborRanges().add(candidateRange);
    levelSetPairs.particleNeighborRanges().upload(stream);
    if (!launchCheckContactCount(spherePairs, spherePairs.contactRanges(), 2, stream) ||
        !launchCheckContactCount(levelSetPairs, levelSetPairs.nodeContactRanges(), 1, stream))
    {
        std::fprintf(stderr, "Device contact count or valid contact prefix failed\n");
        return 1;
    }
    SphereRelatedInteractionStorage sphereHistory;
    LevelSetInteractionStorage nodeHistory;
    if (!checkHistoryCapture(sphereHistory, sphereHistory.contactRanges(), stream) ||
        !checkHistoryCapture(nodeHistory, nodeHistory.nodeContactRanges(), stream))
    {
        std::fprintf(stderr, "Current contact history or owner range capture failed\n");
        return 1;
    }
    if (!launchCheckSphereBatches(stream) || !launchCheckSphereBuildAndUpload(stream) || !launchCheckLevelSetRanges(stream))
    {
        std::fprintf(stderr, "Interaction batch separation or level-set range lookup failed\n");
        return 1;
    }
}
