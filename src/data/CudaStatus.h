/// @file CudaStatus.h
#pragma once

#if FUNDEMGAMMA_HAS_CUDA
#include <cuda_runtime_api.h>

#include <stdexcept>

namespace fundem
{
    /// Propagates an error reported by a CUDA runtime operation.
    inline void throwOnCudaError(cudaError_t status)
    {
        if (status != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }
} // namespace fundem
#endif
