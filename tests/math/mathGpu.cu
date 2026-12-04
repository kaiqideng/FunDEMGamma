/// @file mathGpu.cu
#include "../CudaTestStream.h"
#include "MathChecks.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace
{
    __global__ void runMathChecksKernel(fundem::test::MathChecks checks, int* failedLine)
    {
        *failedLine = checks.run();
    }

    void requireCuda(cudaError_t cudaStatus, const char* operation)
    {
        if (cudaStatus != cudaSuccess)
        {
            std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(cudaStatus));
            std::exit(EXIT_FAILURE);
        }
    }
}

int main()
{
    const fundem::test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    int* deviceFailedLine = nullptr;
    requireCuda(cudaMallocAsync(&deviceFailedLine, sizeof(int), stream), "allocate test result");
    runMathChecksKernel<<<1, 1, 0, stream>>>(fundem::test::MathChecks{}, deviceFailedLine);
    requireCuda(cudaGetLastError(), "runMathChecksKernel launch");

    int failedLine = -1;
    requireCuda(cudaMemcpyAsync(&failedLine, deviceFailedLine, sizeof(failedLine), cudaMemcpyDeviceToHost, stream),
                "read test result");
    requireCuda(cudaStreamSynchronize(stream), "finish result transfer");
    requireCuda(cudaFreeAsync(deviceFailedLine, stream), "free test result");
    return fundem::test::reportMathResult(failedLine);
}
