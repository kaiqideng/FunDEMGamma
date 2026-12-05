/// @file FixedArray.h
#pragma once

#include <cstddef>

#if FUNDEMGAMMA_HAS_CUDA
#include <cuda/std/array>
#else
#include <array>
#endif

namespace fundem
{
    /// Fixed-size array used by host code and by kernels when CUDA is enabled.
    /// @tparam t_value Element type.
    /// @tparam t_size Number of elements.
    template <class t_value, std::size_t t_size>
#if FUNDEMGAMMA_HAS_CUDA
    using FixedArray = cuda::std::array<t_value, t_size>;
#else
    using FixedArray = std::array<t_value, t_size>;
#endif
} // namespace fundem
