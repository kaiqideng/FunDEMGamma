/// @file SphereRelatedInteractionStorage.cpp
#include "SphereRelatedInteractionStorage.h"

#if FUNDEMGAMMA_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace fundem
{
#if FUNDEMGAMMA_HAS_CUDA
    void SphereRelatedInteractionStorage::upload(cudaStream_t stream)
    {
        const int uploadedContactCount = contactCount();
        if (uploadedContactCount < 0)
        {
            throw std::range_error("The final host contact range end offset is negative.");
        }
        const auto sphereCount = contactRanges_.size();
        if (contactHistoryRanges_.size() != sphereCount)
        {
            throw std::invalid_argument("Sphere contact and history ranges must have one row per sphere.");
        }
        if (!contactRanges_.canGrowTo(sphereCount) || !contactHistoryRanges_.canGrowTo(sphereCount))
        {
            throw std::invalid_argument("Uploading sphere ranges would discard existing device rows.");
        }
        if (!contactRanges_.hasMatchingCommonRows(stream))
        {
            throw std::invalid_argument("Sphere contact range values differ between host and device.");
        }
        if (!contactHistoryRanges_.hasMatchingCommonRows(stream))
        {
            throw std::invalid_argument("Sphere history range values differ between host and device.");
        }

        contactRanges_.upload(stream);
        contacts_.upload(stream);
        contactHistoryRanges_.upload(stream);
        contactHistories_.upload(stream);
        bonds_.upload(stream);
        contactCountDevice_ = uploadedContactCount;
    }

    void SphereRelatedInteractionStorage::download(cudaStream_t stream)
    {
        contactRanges_.download(stream);
        contacts_.download(stream);
        contactHistoryRanges_.download(stream);
        contactHistories_.download(stream);
        bonds_.download(stream);
    }

    int SphereRelatedInteractionStorage::downloadContactCount(cudaStream_t stream)
    {
        const int activeContactCount = NeighborRange::downloadTotalCount(contactRanges_, stream);
        contacts_.ensureRowsDevice(static_cast<std::size_t>(activeContactCount), stream);
        contactCountDevice_ = activeContactCount;
        return contactCountDevice_;
    }

    void SphereRelatedInteractionStorage::captureContactHistory(cudaStream_t stream)
    {
        using Current = SphereRelatedContact;
        contactHistories_.assignRowsFromDevice<
            Current::SlaveParticleIndexField, Current::SlidingSpringDeformationField,
            Current::RollingSpringDeformationField, Current::TorsionalSpringDeformationField,
            Current::NormalField>(contacts_, static_cast<std::size_t>(contactCountDevice_), stream);
        contactHistoryRanges_.assignRowsFromDevice<NeighborRange::EndOffsetField>(
            contactRanges_, contactRanges_.device<NeighborRange::EndOffsetField>().size_, stream);
    }
#endif

    NeighborRangeStorage& SphereRelatedInteractionStorage::contactRanges() noexcept
    {
        return contactRanges_;
    }

    const NeighborRangeStorage& SphereRelatedInteractionStorage::contactRanges() const noexcept
    {
        return contactRanges_;
    }

    SphereRelatedContactStorage& SphereRelatedInteractionStorage::contacts() noexcept
    {
        return contacts_;
    }

    const SphereRelatedContactStorage& SphereRelatedInteractionStorage::contacts() const noexcept
    {
        return contacts_;
    }

    ContactHistoryRangeStorage& SphereRelatedInteractionStorage::contactHistoryRanges() noexcept
    {
        return contactHistoryRanges_;
    }

    const ContactHistoryRangeStorage& SphereRelatedInteractionStorage::contactHistoryRanges() const noexcept
    {
        return contactHistoryRanges_;
    }

    SphereRelatedContactHistoryStorage& SphereRelatedInteractionStorage::contactHistories() noexcept
    {
        return contactHistories_;
    }

    const SphereRelatedContactHistoryStorage& SphereRelatedInteractionStorage::contactHistories() const noexcept
    {
        return contactHistories_;
    }

    BondStorage& SphereRelatedInteractionStorage::bonds() noexcept
    {
        return bonds_;
    }

    const BondStorage& SphereRelatedInteractionStorage::bonds() const noexcept
    {
        return bonds_;
    }

    std::vector<std::vector<SphereRelatedContact>>& SphereRelatedInteractionStorage::contactSearchBlocksHost() noexcept
    {
        return contactSearchBlocksHost_;
    }

    void SphereRelatedInteractionStorage::build(const SphereStorage& spheres)
    {
        const std::size_t sphereCount = spheres.size();
        if (sphereCount > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            throw std::length_error("Sphere indices exceed the int index range.");
        }
        if (!contactRanges_.canGrowTo(sphereCount) || !contactHistoryRanges_.canGrowTo(sphereCount))
        {
            throw std::invalid_argument("Sphere count is smaller than the contact or history range row count.");
        }
        contactRanges_.reserveHost(sphereCount);
        contactHistoryRanges_.reserveHost(sphereCount);
        const std::size_t previousContactRangeCount = contactRanges_.size();
        contactRanges_.resizeHost(sphereCount);
        if (previousContactRangeCount > 0 && previousContactRangeCount < sphereCount)
        {
            const int contactEndOffset = contactRanges_.host(previousContactRangeCount - 1).endOffset();
            for (std::size_t sphereIndex = previousContactRangeCount; sphereIndex < sphereCount; ++sphereIndex)
            {
                contactRanges_.host(sphereIndex).setEndOffset(contactEndOffset);
            }
        }
        contactHistoryRanges_.resizeHost(sphereCount);
    }

    void SphereRelatedInteractionStorage::captureContactHistory()
    {
        detail::launchCaptureContactHistory(
            contactHistories_, contactHistoryRanges_, contacts_, contactRanges_, contactCount());
    }

    int SphereRelatedInteractionStorage::contactCount() const noexcept
    {
        const std::size_t ownerCount = contactRanges_.size();
        return ownerCount == 0 ? 0 : contactRanges_.host(ownerCount - 1).endOffset();
    }

} // namespace fundem
