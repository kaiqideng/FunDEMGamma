/// @file SPHParticle.h
#pragma once

#include "particle/types/PointMass.h"
#include "particle/types/SPHParameters.h"

namespace fundem
{
    /// One fluid particle with its individual material, discretization and evolving state.
    class SPHParticle : public PointMass
    {
    public:
        SPHParticle() = default;

        /// Initializes a particle at the specified position and its own reference density.
        SPHParticle(const Vec3& position, const SPHParameters& parameters) noexcept
            : spacing_(parameters.spacing), smoothingLength_(parameters.smoothingLength),
              referenceDensity_(parameters.referenceDensity), soundSpeed_(parameters.soundSpeed),
              dynamicViscosity_(parameters.dynamicViscosity), density_(parameters.referenceDensity)
        {
            setPosition(position);
            setMass(parameters.particleMass());
        }

        constexpr Real mass() const noexcept { return inverseMass() > 0 ? 1 / inverseMass() : 0; }
        constexpr Real spacing() const noexcept { return spacing_; }
        constexpr Real smoothingLength() const noexcept { return smoothingLength_; }
        constexpr Real referenceDensity() const noexcept { return referenceDensity_; }
        constexpr Real soundSpeed() const noexcept { return soundSpeed_; }
        constexpr Real dynamicViscosity() const noexcept { return dynamicViscosity_; }
        constexpr Real supportRadius() const noexcept { return 2 * smoothingLength_; }
        constexpr Real referenceVolume() const noexcept { return spacing_ * spacing_ * spacing_; }
        constexpr Real density() const noexcept { return density_; }
        constexpr Real pressure() const noexcept { return pressure_; }
        constexpr Real densityRate() const noexcept { return densityRate_; }
        constexpr const Vec3& kernelGradientSum() const noexcept { return kernelGradientSum_; }

        constexpr void setDensity(Real density) noexcept { density_ = density; }
        constexpr void setPressure(Real pressure) noexcept { pressure_ = pressure; }
        constexpr void setDensityRate(Real densityRate) noexcept { densityRate_ = densityRate; }
        constexpr void setKernelGradientSum(const Vec3& gradientSum) noexcept { kernelGradientSum_ = gradientSum; }

        /// A fluid particle has a finite mass and a strictly positive density.
        bool isValid() const noexcept
        {
            const SPHParameters parameters{spacing_, smoothingLength_, referenceDensity_, soundSpeed_, dynamicViscosity_};
            return PointMass::isValid() && inverseMass() > 0 && isFinite(mass()) && parameters.isValid() &&
                isFinite(density_) && density_ > 0 && isFinite(pressure_) && isFinite(densityRate_) &&
                isFinite(kernelGradientSum_);
        }

    private:
        Real spacing_{0};                      ///< Initial center spacing [m].
        Real smoothingLength_{0};              ///< Kernel scale [m].
        Real referenceDensity_{0};             ///< Density at zero gauge pressure [kg/m³].
        Real soundSpeed_{0};                   ///< Numerical acoustic speed [m/s].
        Real dynamicViscosity_{0};             ///< Dynamic viscosity [Pa s].
        Real density_{0};                      ///< Current fluid density [kg/m³].
        Real pressure_{0};                     ///< Gauge pressure [Pa].
        Real densityRate_{0};                  ///< Material density rate [kg/(m³ s)].
        Vec3 kernelGradientSum_{Vec3::zero()}; ///< Neighbor-volume-weighted gradient sum [1/m].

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

        using Layout = PointMass::Layout::Append<
            SpacingField, SmoothingLengthField, ReferenceDensityField, SoundSpeedField, DynamicViscosityField,
            DensityField, PressureField, DensityRateField, KernelGradientSumField>;
    };
} // namespace fundem
