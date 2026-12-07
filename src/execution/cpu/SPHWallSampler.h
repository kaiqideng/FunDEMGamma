/// @file SPHWallSampler.h
#pragma once

#include "math/Constants.h"

#include <cstddef>

namespace fundem
{
    class GeometryStorage;
    class SPHWallParticleStorage;

    /// Builds body-local solid-volume samples for the CPU SPH wall boundary.
    class SPHWallSampler
    {
    public:
        /// Appends one rigid owner's samples using a geometry-frame lattice anchored at zero.
        /// @param[out] particles Wall storage receiving the new local and initial world rows.
        /// @param geometries Storage owning the input shape.
        /// @param geometryIndex Index of the input shape.
        /// @param ownerIndex Index identifying the rigid owner in the coupling layer.
        /// @param wallSpacing Length of a quadrature lattice edge [m].
        /// @throws std::invalid_argument for invalid spacing or insufficient shape data.
        /// @throws std::length_error if the lattice exceeds the supported index range.
        void sample(SPHWallParticleStorage& particles, const GeometryStorage& geometries,
                    std::size_t geometryIndex, std::size_t ownerIndex, Real wallSpacing) const;
    };
} // namespace fundem
