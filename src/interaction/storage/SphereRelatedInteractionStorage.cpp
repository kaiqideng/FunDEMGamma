/// @file SphereRelatedInteractionStorage.cpp
#include "SphereRelatedInteractionStorage.h"

#if FUNDEMGAMMA_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>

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
        const int activeContactCount = readContactCountDevice(stream);
        contacts_.ensureRowsDevice(static_cast<std::size_t>(activeContactCount), stream);
        contactCountDevice_ = activeContactCount;
        return contactCountDevice_;
    }

    void SphereRelatedInteractionStorage::captureContactHistory(cudaStream_t stream)
    {
        const auto activeContactCount = static_cast<std::size_t>(contactCountDevice_);
        const auto currentContactRangeOffsetEnds = contactRanges_.device<NeighborRange::EndOffsetField>();
        if (activeContactCount > 0 && activeContactCount > contacts_.device().size)
        {
            throw std::out_of_range("Scanned contact count exceeds the available device contacts.");
        }
        contactHistories_.ensureRowsDevice(activeContactCount, stream);
        contactHistoryRanges_.ensureRowsDevice(currentContactRangeOffsetEnds.size, stream);

        const auto copyRows = [stream](auto destination, auto source, std::size_t rowCount)
        {
            static_assert(std::is_same_v<decltype(destination.data), decltype(source.data)>);
            const cudaError_t status = cudaMemcpyAsync(destination.data, source.data, rowCount * sizeof(*source.data),
                                                       cudaMemcpyDeviceToDevice, stream);
            if (status != cudaSuccess)
            {
                throw std::runtime_error(cudaGetErrorString(status));
            }
        };
        if (activeContactCount > 0)
        {
            using History = SphereRelatedContactHistory;
            using Current = SphereRelatedContact;
            copyRows(contactHistories_.device<History::SlaveParticleIndexField>(),
                     contacts_.device<Current::SlaveParticleIndexField>(), activeContactCount);
            copyRows(contactHistories_.device<History::SlidingSpringDeformationField>(),
                     contacts_.device<Current::SlidingSpringDeformationField>(), activeContactCount);
            copyRows(contactHistories_.device<History::RollingSpringDeformationField>(),
                     contacts_.device<Current::RollingSpringDeformationField>(), activeContactCount);
            copyRows(contactHistories_.device<History::TorsionalSpringDeformationField>(),
                     contacts_.device<Current::TorsionalSpringDeformationField>(), activeContactCount);
            copyRows(contactHistories_.device<History::NormalField>(),
                     contacts_.device<Current::NormalField>(), activeContactCount);
        }
        if (currentContactRangeOffsetEnds.size > 0)
        {
            copyRows(contactHistoryRanges_.device<ContactHistoryRange::EndOffsetField>(), currentContactRangeOffsetEnds, currentContactRangeOffsetEnds.size);
            const cudaError_t status = cudaStreamSynchronize(stream);
            if (status != cudaSuccess)
            {
                throw std::runtime_error(cudaGetErrorString(status));
            }
        }
        contactHistories_.resizeRowsDevice(activeContactCount, stream);
        contactHistoryRanges_.resizeRowsDevice(currentContactRangeOffsetEnds.size, stream);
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
        const auto activeContactCount = static_cast<std::size_t>(contactCount());
        if (activeContactCount > contacts_.size())
        {
            throw std::out_of_range("Scanned contact count exceeds the available host contacts.");
        }
        const std::size_t ownerCount = contactRanges_.size();
        contactHistories_.reserveHost(activeContactCount);
        contactHistoryRanges_.reserveHost(ownerCount);
        contactHistories_.resizeHost(activeContactCount);
        contactHistoryRanges_.resizeHost(ownerCount);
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
                contactHistories_.host(contactIndex).capture(contacts_.host(contactIndex));
            }
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
            for (std::size_t ownerIndex = 0; ownerIndex < ownerCount; ++ownerIndex)
            {
                contactHistoryRanges_.host(ownerIndex).setEndOffset(contactRanges_.host(ownerIndex).endOffset());
            }
        }
    }

    int SphereRelatedInteractionStorage::contactCount() const noexcept
    {
        const std::size_t ownerCount = contactRanges_.size();
        return ownerCount == 0 ? 0 : contactRanges_.host(ownerCount - 1).endOffset();
    }

#if FUNDEMGAMMA_HAS_CUDA
    int SphereRelatedInteractionStorage::readContactCountDevice(cudaStream_t stream) const
    {
        const auto endOffsets = contactRanges_.device<NeighborRange::EndOffsetField>();
        if (endOffsets.size == 0)
        {
            return 0;
        }
        int activeContactCount = 0;
        const int* finalEndOffset = endOffsets.data + (endOffsets.size - 1);
        cudaError_t status = cudaMemcpyAsync(&activeContactCount, finalEndOffset, sizeof(activeContactCount),
                                             cudaMemcpyDeviceToHost, stream);
        if (status == cudaSuccess)
        {
            status = cudaStreamSynchronize(stream);
        }
        else
        {
            throw std::runtime_error(cudaGetErrorString(status));
        }
        if (activeContactCount < 0)
        {
            throw std::range_error("The final device contact range end offset is negative.");
        }
        return activeContactCount;
    }
#endif
} // namespace fundem
