/// @file ParticleMaterial.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"

namespace fundem
{
    /// Density and elastic properties shared by particles with the same particle material index.
    /// Density and Young's modulus must be assigned before the material is valid.
    class ParticleMaterial
    {
    public:
        /// Returns the mass density used to compute particle mass [kg/m³].
        constexpr Real density() const noexcept
        {
            return density_;
        }
        /// Returns Young's modulus of the particle material [Pa].
        constexpr Real youngModulus() const noexcept
        {
            return youngModulus_;
        }
        /// Returns the dimensionless Poisson's ratio of the particle material.
        constexpr Real poissonRatio() const noexcept
        {
            return poissonRatio_;
        }

        /// Checks that all three stored properties are finite and within their physical ranges.
        bool isValid() const noexcept;

        /// Sets the mass density.
        /// @param density Mass density [kg/m³].
        void setDensity(Real density) noexcept;

        /// Sets Young's modulus.
        /// @param youngModulus Young's modulus [Pa].
        void setYoungModulus(Real youngModulus) noexcept;

        /// Sets Poisson's ratio.
        /// @param poissonRatio Dimensionless lateral-to-axial strain ratio.
        void setPoissonRatio(Real poissonRatio) noexcept;

    private:
        Real density_{0};      ///< Mass density [kg/m³].
        Real youngModulus_{0}; ///< Young's modulus [Pa].
        Real poissonRatio_{0}; ///< Dimensionless Poisson's ratio.

    public:
        inline static constexpr auto k_densityMember = &ParticleMaterial::density_;
        using DensityField = MemberField<&k_densityMember>;
        inline static constexpr auto k_youngModulusMember = &ParticleMaterial::youngModulus_;
        using YoungModulusField = MemberField<&k_youngModulusMember>;
        inline static constexpr auto k_poissonRatioMember = &ParticleMaterial::poissonRatio_;
        using PoissonRatioField = MemberField<&k_poissonRatioMember>;

        using Layout = DeviceLayout<DensityField, YoungModulusField, PoissonRatioField>;
    };
} // namespace fundem
