/// @file CudaTestStream.h
#pragma once

#include <cuda_runtime.h>

#include <stdexcept>

namespace fundem::test
{
    /// Owns the nonblocking CUDA stream used by one test.
    class CudaTestStream
    {
    public:
        CudaTestStream()
        {
            const auto status = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
            if (status != cudaSuccess)
            {
                throw std::runtime_error(cudaGetErrorString(status));
            }
        }

        ~CudaTestStream()
        {
            cudaStreamDestroy(stream_);
        }
        CudaTestStream(const CudaTestStream&) = delete;
        CudaTestStream& operator=(const CudaTestStream&) = delete;

        cudaStream_t get() const noexcept
        {
            return stream_;
        }

    private:
        cudaStream_t stream_{nullptr};
    };
} // namespace fundem::test
