/// @file contactHistoryKernel.cu
#include "LevelSetInteractionStorage.h"
#include "SphereRelatedInteractionStorage.h"

#include "data/CudaStatus.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace fundem
{
    namespace
    {
        /// Snapshots all owner offsets and only the springs in the scanned contact prefix.
        /// @tparam t_contact Current sphere-related or level-set contact type.
        /// @tparam t_history Matching spring history type.
        template <class t_contact, class t_history>
        __global__ void captureContactHistoryKernel(
            typename HostDeviceStorage<t_history>::DeviceView histories,
            int* historyEndOffsets,
            typename HostDeviceStorage<t_contact>::ConstDeviceView contacts,
            const int* contactEndOffsets,
            std::size_t ownerCount)
        {
            const std::size_t firstRow = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t stride = gridDim.x * blockDim.x;
            const int contactCount = contactEndOffsets[ownerCount - 1];
            // Preserve the scan's invalid-range sentinel if the source prefix is incomplete.
            const bool validPrefix = contactCount >= 0 && static_cast<std::size_t>(contactCount) <= contacts.size_;
            for (std::size_t ownerIndex = firstRow; ownerIndex < ownerCount; ownerIndex += stride)
            {
                historyEndOffsets[ownerIndex] = validPrefix ? contactEndOffsets[ownerIndex] : -1;
            }
            if (!validPrefix)
            {
                return;
            }
            for (std::size_t contactRow = firstRow; contactRow < static_cast<std::size_t>(contactCount);
                 contactRow += stride)
            {
                const auto history = histories.row(contactRow);
                const auto contact = contacts.row(contactRow);
                history.template get<typename t_history::SlaveParticleIndexField>() =
                    contact.template get<Contact::SlaveParticleIndexField>();
                if constexpr (std::is_same_v<t_contact, SphereRelatedContact>)
                {
                    history.template get<SphereRelatedContactHistory::SlidingSpringDeformationField>() =
                        contact.template get<SphereRelatedContact::SlidingSpringDeformationField>();
                    history.template get<SphereRelatedContactHistory::RollingSpringDeformationField>() =
                        contact.template get<SphereRelatedContact::RollingSpringDeformationField>();
                    history.template get<SphereRelatedContactHistory::TorsionalSpringDeformationField>() =
                        contact.template get<SphereRelatedContact::TorsionalSpringDeformationField>();
                    history.template get<SphereRelatedContactHistory::NormalField>() =
                        contact.template get<Contact::NormalField>();
                }
                else
                {
                    history.template get<LevelSetContactHistory::TangentialSpringDeformationField>() =
                        contact.template get<LevelSetContact::TangentialSpringDeformationField>();
                }
            }
        }

        /// Reuses device history storage and enqueues the snapshot before the next contact search.
        /// @tparam t_history Destination history type.
        /// @tparam t_contact Source contact type from the same interaction batch.
        /// @param[in,out] histories Spring history rows with capacity for the current contact table.
        /// @param[in,out] historyRanges Previous-step range ends for every search owner.
        /// @param stream Stream ordering both tables and their next readers.
        template <class t_history, class t_contact>
        void launchCaptureContactHistory(
            HostDeviceStorage<t_history>& histories,
            ContactHistoryRangeStorage& historyRanges,
            const HostDeviceStorage<t_contact>& contacts,
            const NeighborRangeStorage& contactRanges,
            cudaStream_t stream)
        {
            const auto endOffsets = contactRanges.device<NeighborRange::EndOffsetField>();
            historyRanges.resizeRowsDevice(endOffsets.size_, stream);
            if (endOffsets.size_ == 0)
            {
                return;
            }

            const auto contactView = contacts.readOnlyDevice();
            histories.ensureRowsDevice(contactView.size_, stream);
            // Bound idle work when a large contact allocation survives an unloading step.
            constexpr unsigned k_threadsPerBlock = 128;
            constexpr std::size_t k_maximumBlockCount = 1024;
            const std::size_t rowCount = std::max(endOffsets.size_, contactView.size_);
            const auto blockCount = std::min(k_maximumBlockCount, 1 + (rowCount - 1) / k_threadsPerBlock);
            captureContactHistoryKernel<t_contact, t_history><<<blockCount, k_threadsPerBlock, 0, stream>>>(
                histories.device(), historyRanges.device().data_, contactView, endOffsets.data_, endOffsets.size_);
            throwOnCudaError(cudaGetLastError());
        }
    } // namespace

    void SphereRelatedInteractionStorage::captureContactHistory(cudaStream_t stream)
    {
        launchCaptureContactHistory(contactHistories_, contactHistoryRanges_, contacts_, contactRanges_, stream);
    }

    void LevelSetInteractionStorage::captureContactHistory(cudaStream_t stream)
    {
        launchCaptureContactHistory(contactHistories_, contactHistoryRanges_, contacts_, nodeContactRanges_, stream);
    }
} // namespace fundem
