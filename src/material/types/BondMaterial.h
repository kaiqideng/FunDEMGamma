/// @file BondMaterial.h
#pragma once

#include "data/DeviceLayout.h"
#include "math/Constants.h"

namespace fundem
{
    /// Stores elastic, strength and fracture properties shared by bonds of one material.
    class BondMaterial
    {
    public:
        /// Activation state shared by fracture and stiffness softening for this material.
        enum class FractureMode : unsigned char
        {
            Disabled, FractureOnly, StiffnessSoftening
        };

        /// Returns the bond Young's modulus [Pa].
        constexpr Real youngModulus() const noexcept
        {
            return youngModulus_;
        }
        /// Returns the dimensionless bond Poisson's ratio.
        constexpr Real poissonRatio() const noexcept
        {
            return poissonRatio_;
        }
        /// Returns the shear strength at zero normal stress [Pa].
        constexpr Real cohesion() const noexcept
        {
            return cohesion_;
        }
        /// Returns the tensile strength at damage initiation [Pa].
        constexpr Real tensileStrength() const noexcept
        {
            return tensileStrength_;
        }
        /// Returns the dimensionless internal friction coefficient.
        constexpr Real internalFrictionCoefficient() const noexcept
        {
            return internalFrictionCoefficient_;
        }
        /// Computes the internal friction angle from the stored coefficient [rad].
        Real internalFrictionAngle() const noexcept;
        /// Returns the critical energy release rate for opening [J/m²].
        constexpr Real modeICriticalEnergy() const noexcept
        {
            return modeICriticalEnergy_;
        }
        /// Returns the critical energy release rate for shear [J/m²].
        constexpr Real modeIICriticalEnergy() const noexcept
        {
            return modeIICriticalEnergy_;
        }
        /// Returns the dimensionless Benzeggagh–Kenane mixed-mode exponent.
        constexpr Real modeMixityExponent() const noexcept
        {
            return modeMixityExponent_;
        }

        /// Reports whether the material can initiate bond fracture.
        FUNDEM_MATH_HD constexpr bool isFractureEnabled() const noexcept
        {
            return fractureMode_ == FractureMode::FractureOnly || isStiffnessSofteningEnabled();
        }
        /// Reports whether damage evolves through stiffness softening.
        FUNDEM_MATH_HD constexpr bool isStiffnessSofteningEnabled() const noexcept
        {
            return fractureMode_ == FractureMode::StiffnessSoftening;
        }

        /// Disabling fracture also clears stiffness softening. Repeated activation preserves the current mode.
        void setFractureEnabled(bool enabled) noexcept;
        /// Changes stiffness softening only while fracture is enabled.
        void setStiffnessSofteningEnabled(bool enabled) noexcept;

        /// Checks the material ranges. Enabled fracture requires positive tensile strength and cohesion.
        bool isValid() const noexcept;

        /// Sets the bond Young's modulus.
        /// @param youngModulus Bond Young's modulus [Pa].
        void setYoungModulus(Real youngModulus) noexcept;

        /// Sets the dimensionless bond Poisson's ratio.
        /// @param poissonRatio Dimensionless bond Poisson's ratio.
        void setPoissonRatio(Real poissonRatio) noexcept;

        /// Sets the shear strength at zero normal stress.
        /// @param cohesion Shear strength at zero normal stress [Pa].
        void setCohesion(Real cohesion) noexcept;

        /// Sets the tensile strength at damage initiation.
        /// @param tensileStrength Tensile strength at damage initiation [Pa].
        void setTensileStrength(Real tensileStrength) noexcept;

        /// Sets the dimensionless internal friction coefficient.
        /// @param internalFrictionCoefficient Dimensionless internal friction coefficient.
        void setInternalFrictionCoefficient(Real internalFrictionCoefficient) noexcept;

        /// Converts the angle to its tangent. An angle outside the physical interval gives a NaN coefficient.
        /// @param internalFrictionAngle Internal friction angle in [0, pi/2) [rad].
        void setInternalFrictionAngle(Real internalFrictionAngle) noexcept;

        /// Sets the critical energy release rate for opening.
        /// @param modeICriticalEnergy Critical energy release rate for opening [J/m²].
        void setModeICriticalEnergy(Real modeICriticalEnergy) noexcept;

        /// Sets the critical energy release rate for shear.
        /// @param modeIICriticalEnergy Critical energy release rate for shear [J/m²].
        void setModeIICriticalEnergy(Real modeIICriticalEnergy) noexcept;

        /// Sets the dimensionless Benzeggagh–Kenane mixed-mode exponent.
        /// @param modeMixityExponent Dimensionless Benzeggagh-Kenane mixed-mode exponent.
        void setModeMixityExponent(Real modeMixityExponent) noexcept;

    private:
        static constexpr Real k_defaultModeMixityExponent = 1.75;

        Real youngModulus_{0};         ///< Bond Young's modulus [Pa].
        Real poissonRatio_{0};         ///< Dimensionless bond Poisson's ratio.
        Real cohesion_{0};             ///< Shear strength at zero normal stress [Pa].
        Real tensileStrength_{0};      ///< Tensile strength at damage initiation [Pa].
        Real internalFrictionCoefficient_{0}; ///< Dimensionless internal friction coefficient.
        Real modeICriticalEnergy_{0};  ///< Critical energy release rate for opening [J/m²].
        Real modeIICriticalEnergy_{0}; ///< Critical energy release rate for shear [J/m²].
        Real modeMixityExponent_{k_defaultModeMixityExponent}; ///< Dimensionless Benzeggagh-Kenane mixed-mode exponent.
        FractureMode fractureMode_{FractureMode::Disabled}; ///< Fracture and stiffness-softening activation state.

    public:
        inline static constexpr auto k_youngModulusMember = &BondMaterial::youngModulus_;
        using YoungModulusField = MemberField<&k_youngModulusMember>;
        inline static constexpr auto k_poissonRatioMember = &BondMaterial::poissonRatio_;
        using PoissonRatioField = MemberField<&k_poissonRatioMember>;
        inline static constexpr auto k_cohesionMember = &BondMaterial::cohesion_;
        using CohesionField = MemberField<&k_cohesionMember>;
        inline static constexpr auto k_tensileStrengthMember = &BondMaterial::tensileStrength_;
        using TensileStrengthField = MemberField<&k_tensileStrengthMember>;
        inline static constexpr auto k_internalFrictionCoefficientMember = &BondMaterial::internalFrictionCoefficient_;
        using InternalFrictionCoefficientField = MemberField<&k_internalFrictionCoefficientMember>;
        inline static constexpr auto k_modeICriticalEnergyMember = &BondMaterial::modeICriticalEnergy_;
        using ModeICriticalEnergyField = MemberField<&k_modeICriticalEnergyMember>;
        inline static constexpr auto k_modeIICriticalEnergyMember = &BondMaterial::modeIICriticalEnergy_;
        using ModeIICriticalEnergyField = MemberField<&k_modeIICriticalEnergyMember>;
        inline static constexpr auto k_modeMixityExponentMember = &BondMaterial::modeMixityExponent_;
        using ModeMixityExponentField = MemberField<&k_modeMixityExponentMember>;
        inline static constexpr auto k_fractureModeMember = &BondMaterial::fractureMode_;
        using FractureModeField = MemberField<&k_fractureModeMember>;

        using Layout = DeviceLayout<YoungModulusField, PoissonRatioField, CohesionField, TensileStrengthField,
                                    InternalFrictionCoefficientField, ModeICriticalEnergyField, ModeIICriticalEnergyField,
                                    ModeMixityExponentField, FractureModeField>;
    };
} // namespace fundem
