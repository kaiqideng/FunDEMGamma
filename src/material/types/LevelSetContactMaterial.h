/// @file LevelSetContactMaterial.h
#pragma once

#include "data/DeviceLayout.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "math/Constants.h"

namespace fundem
{
    /// Defines level-set nodal contact coefficients shared by an unordered pair of particle materials.
    class LevelSetContactMaterial
    {
    public:
        /// Returns the lower particle material row, or -1 when unbound.
        constexpr int firstParticleMaterialIndex() const noexcept
        {
            return firstParticleMaterialIndex_;
        }
        /// Returns the higher particle material row, or -1 when unbound.
        constexpr int secondParticleMaterialIndex() const noexcept
        {
            return secondParticleMaterialIndex_;
        }
        /// Returns the normal spring stiffness per unit tributary area [N/m³].
        constexpr Real normalStiffnessPerUnitArea() const noexcept
        {
            return normalStiffnessPerUnitArea_;
        }
        /// Returns the tangential spring stiffness per unit tributary area [N/m³].
        constexpr Real tangentialStiffnessPerUnitArea() const noexcept
        {
            return tangentialStiffnessPerUnitArea_;
        }
        /// Returns the normal dashpot coefficient for the particle pair [N·s/m].
        constexpr Real normalDampingCoefficient() const noexcept
        {
            return normalDampingCoefficient_;
        }
        /// Returns the tangential dashpot coefficient for the particle pair [N·s/m].
        constexpr Real tangentialDampingCoefficient() const noexcept
        {
            return tangentialDampingCoefficient_;
        }
        /// Returns the dimensionless tangential friction coefficient.
        constexpr Real tangentialFrictionCoefficient() const noexcept
        {
            return tangentialFrictionCoefficient_;
        }
        /// Returns the dimensionless damping ratio for this pair.
        constexpr Real dissipationCoefficient() const noexcept
        {
            return dissipationCoefficient_;
        }
        /// Reports whether the material uses prescribed dashpot coefficients.
        constexpr bool isDashpotDampingEnabled() const noexcept
        {
            return dashpotDampingEnabled_;
        }

        /// Checks that the stored particle material indices are assigned and ordered and that all coefficients are valid.
        bool isValid() const noexcept;

        /// Stores the two ParticleMaterialStorage rows in ascending order, including equal-material pairs.
        /// @param particleMaterialStorage Host table used to check both material indices.
        /// @param firstParticleMaterialIndex Index of either particle material.
        /// @param secondParticleMaterialIndex Index of the other particle material.
        /// @throws std::out_of_range if either index is outside the host particle material table.
        void setParticleMaterialIndices(
            const ParticleMaterialStorage& particleMaterialStorage,
            int firstParticleMaterialIndex,
            int secondParticleMaterialIndex);
        /// Sets the normal spring stiffness per unit tributary area.
        /// @param normalStiffnessPerUnitArea Normal stiffness per unit tributary area [N/m³].
        void setNormalStiffnessPerUnitArea(Real normalStiffnessPerUnitArea) noexcept;
        /// Sets the tangential spring stiffness per unit tributary area.
        /// @param tangentialStiffnessPerUnitArea Tangential stiffness per unit tributary area [N/m³].
        void setTangentialStiffnessPerUnitArea(Real tangentialStiffnessPerUnitArea) noexcept;
        /// Sets the normal dashpot coefficient for the particle pair.
        /// @param normalDampingCoefficient Normal dashpot coefficient for the particle pair [N·s/m].
        void setNormalDampingCoefficient(Real normalDampingCoefficient) noexcept;
        /// Sets the tangential dashpot coefficient for the particle pair.
        /// @param tangentialDampingCoefficient Tangential dashpot coefficient for the particle pair [N·s/m].
        void setTangentialDampingCoefficient(Real tangentialDampingCoefficient) noexcept;
        /// Sets the dimensionless tangential friction coefficient.
        /// @param tangentialFrictionCoefficient Dimensionless tangential friction coefficient.
        void setTangentialFrictionCoefficient(Real tangentialFrictionCoefficient) noexcept;
        /// Sets the dimensionless damping ratio for this pair.
        /// @param dissipationCoefficient Dimensionless damping ratio for this particle material pair.
        void setDissipationCoefficient(Real dissipationCoefficient) noexcept;
        /// Converts normal restitution in [0, 1] to the stored dissipation coefficient.
        /// Values outside the interval produce a NaN coefficient.
        void setRestitutionCoefficient(Real restitutionCoefficient) noexcept;
        /// Selects the prescribed dashpot coefficients.
        void setDashpotDampingEnabled(bool enabled) noexcept;

    private:
        int firstParticleMaterialIndex_{-1};              ///< Lower row in ParticleMaterialStorage, or -1 when unassigned.
        int secondParticleMaterialIndex_{-1};             ///< Higher row in ParticleMaterialStorage, or -1 when unassigned.
        Real normalStiffnessPerUnitArea_{0};      ///< Normal stiffness per unit tributary area [N/m³].
        Real tangentialStiffnessPerUnitArea_{0};  ///< Tangential stiffness per unit tributary area [N/m³].
        Real normalDampingCoefficient_{0};        ///< Normal dashpot coefficient for the particle pair [N·s/m].
        Real tangentialDampingCoefficient_{0};    ///< Tangential dashpot coefficient for the particle pair [N·s/m].
        Real tangentialFrictionCoefficient_{0};   ///< Dimensionless tangential friction coefficient.
        Real dissipationCoefficient_{0};       ///< Dimensionless damping ratio for this particle material pair.
        bool dashpotDampingEnabled_{false};              ///< Selects the prescribed dashpot coefficients.

    public:
        inline static constexpr auto k_firstParticleMaterialIndexMember = &LevelSetContactMaterial::firstParticleMaterialIndex_;
        using FirstParticleMaterialIndexField = MemberField<&k_firstParticleMaterialIndexMember>;
        inline static constexpr auto k_secondParticleMaterialIndexMember = &LevelSetContactMaterial::secondParticleMaterialIndex_;
        using SecondParticleMaterialIndexField = MemberField<&k_secondParticleMaterialIndexMember>;
        inline static constexpr auto k_normalStiffnessPerUnitAreaMember = &LevelSetContactMaterial::normalStiffnessPerUnitArea_;
        using NormalStiffnessPerUnitAreaField = MemberField<&k_normalStiffnessPerUnitAreaMember>;
        inline static constexpr auto k_tangentialStiffnessPerUnitAreaMember = &LevelSetContactMaterial::tangentialStiffnessPerUnitArea_;
        using TangentialStiffnessPerUnitAreaField = MemberField<&k_tangentialStiffnessPerUnitAreaMember>;
        inline static constexpr auto k_normalDampingCoefficientMember = &LevelSetContactMaterial::normalDampingCoefficient_;
        using NormalDampingCoefficientField = MemberField<&k_normalDampingCoefficientMember>;
        inline static constexpr auto k_tangentialDampingCoefficientMember = &LevelSetContactMaterial::tangentialDampingCoefficient_;
        using TangentialDampingCoefficientField = MemberField<&k_tangentialDampingCoefficientMember>;
        inline static constexpr auto k_tangentialFrictionCoefficientMember = &LevelSetContactMaterial::tangentialFrictionCoefficient_;
        using TangentialFrictionCoefficientField = MemberField<&k_tangentialFrictionCoefficientMember>;
        inline static constexpr auto k_dissipationCoefficientMember = &LevelSetContactMaterial::dissipationCoefficient_;
        using DissipationCoefficientField = MemberField<&k_dissipationCoefficientMember>;
        inline static constexpr auto k_dashpotDampingEnabledMember = &LevelSetContactMaterial::dashpotDampingEnabled_;
        using DashpotDampingEnabledField = MemberField<&k_dashpotDampingEnabledMember>;

        using Layout = DeviceLayout<FirstParticleMaterialIndexField, SecondParticleMaterialIndexField, NormalStiffnessPerUnitAreaField,
                                    TangentialStiffnessPerUnitAreaField, NormalDampingCoefficientField,
                                    TangentialDampingCoefficientField, TangentialFrictionCoefficientField,
                                    DissipationCoefficientField, DashpotDampingEnabledField>;
    };
} // namespace fundem
