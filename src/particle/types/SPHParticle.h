/// @file SPHParticle.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"
#include "math/Vec3.h"
#include "particle/types/PointMass.h"
#include "particle/types/SPHParameters.h"

namespace fundem
{
    /// Fluid particle with its own reference scales, mass and evolving weakly compressible state.
    class SPHParticle : public PointMass
    {
    public:
        /// Creates a default row for storage allocation. The row needs a fluid state before insertion.
        SPHParticle() = default;

        /// Initializes the fluid particle using its reference mass, density and zero gauge pressure.
        /// @param position Initial position in world coordinates [m].
        /// @param parameters Per-particle reference discretization and material values.
        SPHParticle(const Vec3& position, const SPHParameters& parameters) noexcept;

        /// Returns the particle mass [kg], or zero when the inverse mass is not positive.
        constexpr Real mass() const noexcept
        {
            return inverseMass() > 0 ? 1 / inverseMass() : 0;
        }

        /// Returns the initial center spacing [m].
        constexpr Real spacing() const noexcept
        {
            return spacing_;
        }

        /// Returns the Wendland kernel scale [m].
        constexpr Real smoothingLength() const noexcept
        {
            return smoothingLength_;
        }

        /// Returns the density at zero gauge pressure [kg/m³].
        constexpr Real referenceDensity() const noexcept
        {
            return referenceDensity_;
        }

        /// Returns the numerical acoustic speed [m/s].
        constexpr Real soundSpeed() const noexcept
        {
            return soundSpeed_;
        }

        /// Returns the Newtonian dynamic viscosity [Pa s].
        constexpr Real dynamicViscosity() const noexcept
        {
            return dynamicViscosity_;
        }

        /// Returns the Wendland kernel support radius [m].
        constexpr Real supportRadius() const noexcept
        {
            return 2 * smoothingLength_;
        }

        /// Returns the initial volume represented by the particle [m³].
        constexpr Real referenceVolume() const noexcept
        {
            return spacing_ * spacing_ * spacing_;
        }

        /// Returns the current fluid density [kg/m³].
        constexpr Real density() const noexcept
        {
            return density_;
        }

        /// Returns the current gauge pressure [Pa].
        constexpr Real pressure() const noexcept
        {
            return pressure_;
        }

        /// Returns the current material density rate [kg/(m³ s)].
        constexpr Real densityRate() const noexcept
        {
            return densityRate_;
        }

        /// Borrows the neighbor-volume-weighted kernel gradient sum while this particle row remains valid [1/m].
        constexpr const Vec3& kernelGradientSum() const noexcept
        {
            return kernelGradientSum_;
        }

        /// Replaces the current fluid density.
        /// @param density Fluid density [kg/m³].
        constexpr void setDensity(Real density) noexcept
        {
            density_ = density;
        }

        /// Replaces the current gauge pressure.
        /// @param pressure Gauge pressure [Pa].
        constexpr void setPressure(Real pressure) noexcept
        {
            pressure_ = pressure;
        }

        /// Replaces the current material density rate.
        /// @param densityRate Material density rate [kg/(m³ s)].
        constexpr void setDensityRate(Real densityRate) noexcept
        {
            densityRate_ = densityRate;
        }

        /// Replaces the neighbor-volume-weighted kernel gradient sum.
        /// @param kernelGradientSum Volume-weighted sum in world coordinates [1/m].
        constexpr void setKernelGradientSum(const Vec3& kernelGradientSum) noexcept
        {
            kernelGradientSum_ = kernelGradientSum;
        }

        /// Checks finite state, positive fluid mass and density, and valid reference discretization.
        bool isValid() const noexcept;

    private:
        Real spacing_{}; ///< Initial center spacing [m].
        Real smoothingLength_{}; ///< Wendland kernel scale [m].
        Real referenceDensity_{}; ///< Density at zero gauge pressure [kg/m³].
        Real soundSpeed_{}; ///< Numerical acoustic speed [m/s].
        Real dynamicViscosity_{}; ///< Newtonian dynamic viscosity [Pa s].
        Real density_{}; ///< Current fluid density [kg/m³].
        Real pressure_{}; ///< Gauge pressure [Pa].
        Real densityRate_{}; ///< Material density rate [kg/(m³ s)].
        Vec3 kernelGradientSum_{Vec3::zero()}; ///< Neighbor-volume-weighted gradient sum in world coordinates [1/m].

    public:
        inline static constexpr auto k_spacingMember = &SPHParticle::spacing_;
        using SpacingField = MemberField<&k_spacingMember>;
        inline static constexpr auto k_smoothingLengthMember = &SPHParticle::smoothingLength_;
        using SmoothingLengthField = MemberField<&k_smoothingLengthMember>;
        inline static constexpr auto k_referenceDensityMember = &SPHParticle::referenceDensity_;
        using ReferenceDensityField = MemberField<&k_referenceDensityMember>;
        inline static constexpr auto k_soundSpeedMember = &SPHParticle::soundSpeed_;
        using SoundSpeedField = MemberField<&k_soundSpeedMember>;
        inline static constexpr auto k_dynamicViscosityMember = &SPHParticle::dynamicViscosity_;
        using DynamicViscosityField = MemberField<&k_dynamicViscosityMember>;
        inline static constexpr auto k_densityMember = &SPHParticle::density_;
        using DensityField = MemberField<&k_densityMember>;
        inline static constexpr auto k_pressureMember = &SPHParticle::pressure_;
        using PressureField = MemberField<&k_pressureMember>;
        inline static constexpr auto k_densityRateMember = &SPHParticle::densityRate_;
        using DensityRateField = MemberField<&k_densityRateMember>;
        inline static constexpr auto k_kernelGradientSumMember = &SPHParticle::kernelGradientSum_;
        using KernelGradientSumField = MemberField<&k_kernelGradientSumMember>;

        using Layout = PointMass::Layout::Append<SpacingField,
                                                 SmoothingLengthField,
                                                 ReferenceDensityField,
                                                 SoundSpeedField,
                                                 DynamicViscosityField,
                                                 DensityField,
                                                 PressureField,
                                                 DensityRateField,
                                                 KernelGradientSumField>;
    };
} // namespace fundem
