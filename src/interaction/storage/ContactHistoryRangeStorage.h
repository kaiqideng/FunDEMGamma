/// @file ContactHistoryRangeStorage.h
#pragma once

#include "data/HostDeviceStorage.h"
#include "interaction/storage/NeighborRangeStorage.h"

#include <cstddef>
#include <stdexcept>

namespace fundem
{
    /// Exclusive contact-history end offsets per owner. New owners start with offset zero.
    using ContactHistoryRangeStorage = HostDeviceStorage<int>;

    namespace detail
    {
        /// Copies active host contacts and all owner offsets, including gaps and newly empty ranges.
        /// @tparam t_history History record that captures the corresponding contact.
        /// @tparam t_contact Current contact record for one interaction batch.
        template <class t_history, class t_contact>
        void launchCaptureContactHistory(
            HostDeviceStorage<t_history>& contactHistories,
            ContactHistoryRangeStorage& contactHistoryRanges,
            const HostDeviceStorage<t_contact>& contacts,
            const NeighborRangeStorage& contactRanges,
            int contactCount)
        {
            const auto activeContactCount = static_cast<std::size_t>(contactCount);
            if (activeContactCount > contacts.size())
            {
                throw std::out_of_range("Scanned contact count exceeds the available host contacts.");
            }
            const std::size_t ownerCount = contactRanges.size();
            contactHistories.reserveHost(activeContactCount);
            contactHistoryRanges.reserveHost(ownerCount);
            contactHistories.resizeHost(activeContactCount);
            contactHistoryRanges.resizeHost(ownerCount);
#if defined(_OPENMP)
            constexpr std::size_t k_parallelHistoryRowCount = 32768;
#pragma omp parallel if(activeContactCount + ownerCount >= k_parallelHistoryRowCount)
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
                for (std::size_t contactIndex = 0; contactIndex < activeContactCount; ++contactIndex)
                {
                    contactHistories.host(contactIndex).capture(contacts.host(contactIndex));
                }
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
                for (std::size_t ownerIndex = 0; ownerIndex < ownerCount; ++ownerIndex)
                {
                    contactHistoryRanges.host(ownerIndex) = contactRanges.host(ownerIndex).endOffset();
                }
            }
        }
    } // namespace detail
} // namespace fundem
