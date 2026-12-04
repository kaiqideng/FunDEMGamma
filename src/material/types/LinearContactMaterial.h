/// @file LinearContactMaterial.h
#pragma once

#include "data/DeviceLayout.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "math/Constants.h"

namespace fundem
{
    /// Defines sphere-related contact coefficients shared by an unordered pair of particle materials.
    class LinearContactMaterial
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
        /// Returns the normal spring stiffness [N/m].
        constexpr Real normalStiffness() const noexcept
        {
            return normalStiffness_;
        }
        /// Returns the sliding spring stiffness [N/m].
        constexpr Real slidingStiffness() const noexcept
        {
            return slidingStiffness_;
        }
        /// Returns the length-scaled rolling spring stiffness [N/m].
        constexpr Real rollingStiffness() const noexcept
        {
            return rollingStiffness_;
        }
        /// Returns the length-scaled torsional spring stiffness [N/m].
        constexpr Real torsionalStiffness() const noexcept
        {
            return torsionalStiffness_;
        }
        /// Returns the normal dashpot coefficient [N·s/m].
        constexpr Real normalDampingCoefficient() const noexcept
        {
            return normalDampingCoefficient_;
        }
        /// Returns the sliding dashpot coefficient [N·s/m].
        constexpr Real slidingDampingCoefficient() const noexcept
        {
            return slidingDampingCoefficient_;
        }
        /// Returns the length-scaled rolling dashpot coefficient [N·s/m].
        constexpr Real rollingDampingCoefficient() const noexcept
        {
            return rollingDampingCoefficient_;
        }
        /// Returns the length-scaled torsional dashpot coefficient [N·s/m].
        constexpr Real torsionalDampingCoefficient() const noexcept
        {
            return torsionalDampingCoefficient_;
        }
        /// Returns the sliding friction coefficient [1].
        constexpr Real slidingFrictionCoefficient() const noexcept
        {
            return slidingFrictionCoefficient_;
        }
        /// Returns the rolling friction coefficient [1].
        constexpr Real rollingFrictionCoefficient() const noexcept
        {
            return rollingFrictionCoefficient_;
        }
        /// Returns the torsional friction coefficient [1].
        constexpr Real torsionalFrictionCoefficient() const noexcept
        {
            return torsionalFrictionCoefficient_;
        }
        /// Returns the dimensionless damping ratio for this pair.
        constexpr Real dissipationCoefficient() const noexcept
        {
            return dissipationCoefficient_;
        }
        /// Reports whether the material uses prescribed linear stiffnesses.
        constexpr bool isStiffnessEnabled() const noexcept
        {
            return stiffnessEnabled_;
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
        /// Sets the normal spring stiffness.
        /// @param normalStiffness Normal spring stiffness [N/m].
        void setNormalStiffness(Real normalStiffness) noexcept;
        /// Sets the sliding spring stiffness.
        /// @param slidingStiffness Sliding spring stiffness [N/m].
        void setSlidingStiffness(Real slidingStiffness) noexcept;
        /// Sets the length-scaled rolling spring stiffness.
        /// @param rollingStiffness Length-scaled rolling spring stiffness [N/m].
        void setRollingStiffness(Real rollingStiffness) noexcept;
        /// Sets the length-scaled torsional spring stiffness.
        /// @param torsionalStiffness Length-scaled torsional spring stiffness [N/m].
        void setTorsionalStiffness(Real torsionalStiffness) noexcept;
        /// Sets the normal dashpot coefficient.
        /// @param normalDampingCoefficient Normal dashpot coefficient [N·s/m].
        void setNormalDampingCoefficient(Real normalDampingCoefficient) noexcept;
        /// Sets the sliding dashpot coefficient.
        /// @param slidingDampingCoefficient Sliding dashpot coefficient [N·s/m].
        void setSlidingDampingCoefficient(Real slidingDampingCoefficient) noexcept;
        /// Sets the length-scaled rolling dashpot coefficient.
        /// @param rollingDampingCoefficient Length-scaled rolling dashpot coefficient [N·s/m].
        void setRollingDampingCoefficient(Real rollingDampingCoefficient) noexcept;
        /// Sets the length-scaled torsional dashpot coefficient.
        /// @param torsionalDampingCoefficient Length-scaled torsional dashpot coefficient [N·s/m].
        void setTorsionalDampingCoefficient(Real torsionalDampingCoefficient) noexcept;
        /// Sets the sliding friction coefficient.
        /// @param slidingFrictionCoefficient Sliding friction coefficient [1].
        void setSlidingFrictionCoefficient(Real slidingFrictionCoefficient) noexcept;
        /// Sets the rolling friction coefficient.
        /// @param rollingFrictionCoefficient Rolling friction coefficient [1].
        void setRollingFrictionCoefficient(Real rollingFrictionCoefficient) noexcept;
        /// Sets the torsional friction coefficient.
        /// @param torsionalFrictionCoefficient Torsional friction coefficient [1].
        void setTorsionalFrictionCoefficient(Real torsionalFrictionCoefficient) noexcept;
        /// Sets the dimensionless damping ratio for this pair.
        /// @param dissipationCoefficient Dimensionless damping ratio for this particle material pair.
        void setDissipationCoefficient(Real dissipationCoefficient) noexcept;
        /// Converts normal restitution in [0, 1] to the stored dissipation coefficient.
        /// Values outside the interval produce a NaN coefficient.
        void setRestitutionCoefficient(Real restitutionCoefficient) noexcept;
        /// Selects the four prescribed linear stiffnesses.
        void setStiffnessEnabled(bool enabled) noexcept;
        /// Selects the prescribed dashpot coefficients.
        void setDashpotDampingEnabled(bool enabled) noexcept;

    private:
        int firstParticleMaterialIndex_{-1};          ///< Lower row in ParticleMaterialStorage, or -1 when unassigned.
        int secondParticleMaterialIndex_{-1};         ///< Higher row in ParticleMaterialStorage, or -1 when unassigned.
        Real normalStiffness_{0};             ///< Normal spring stiffness [N/m].
        Real slidingStiffness_{0};            ///< Sliding spring stiffness [N/m].
        Real rollingStiffness_{0};            ///< Length-scaled rolling spring stiffness [N/m].
        Real torsionalStiffness_{0};          ///< Length-scaled torsional spring stiffness [N/m].
        Real normalDampingCoefficient_{0};    ///< Normal dashpot coefficient [N·s/m].
        Real slidingDampingCoefficient_{0};   ///< Sliding dashpot coefficient [N·s/m].
        Real rollingDampingCoefficient_{0};   ///< Length-scaled rolling dashpot coefficient [N·s/m].
        Real torsionalDampingCoefficient_{0}; ///< Length-scaled torsional dashpot coefficient [N·s/m].
        Real slidingFrictionCoefficient_{0};  ///< Sliding friction coefficient [1].
        Real rollingFrictionCoefficient_{0};  ///< Rolling friction coefficient [1].
        Real torsionalFrictionCoefficient_{0}; ///< Torsional friction coefficient [1].
        Real dissipationCoefficient_{0};       ///< Dimensionless damping ratio for this particle material pair.
        bool stiffnessEnabled_{false};        ///< Selects the four prescribed linear stiffnesses.
        bool dashpotDampingEnabled_{false};          ///< Selects the prescribed dashpot coefficients.

    public:
        inline static constexpr auto k_firstParticleMaterialIndexMember = &LinearContactMaterial::firstParticleMaterialIndex_;
        using FirstParticleMaterialIndexField = MemberField<&k_firstParticleMaterialIndexMember>;
        inline static constexpr auto k_secondParticleMaterialIndexMember = &LinearContactMaterial::secondParticleMaterialIndex_;
        using SecondParticleMaterialIndexField = MemberField<&k_secondParticleMaterialIndexMember>;
        inline static constexpr auto k_normalStiffnessMember = &LinearContactMaterial::normalStiffness_;
        using NormalStiffnessField = MemberField<&k_normalStiffnessMember>;
        inline static constexpr auto k_slidingStiffnessMember = &LinearContactMaterial::slidingStiffness_;
        using SlidingStiffnessField = MemberField<&k_slidingStiffnessMember>;
        inline static constexpr auto k_rollingStiffnessMember = &LinearContactMaterial::rollingStiffness_;
        using RollingStiffnessField = MemberField<&k_rollingStiffnessMember>;
        inline static constexpr auto k_torsionalStiffnessMember = &LinearContactMaterial::torsionalStiffness_;
        using TorsionalStiffnessField = MemberField<&k_torsionalStiffnessMember>;
        inline static constexpr auto k_normalDampingCoefficientMember = &LinearContactMaterial::normalDampingCoefficient_;
        using NormalDampingCoefficientField = MemberField<&k_normalDampingCoefficientMember>;
        inline static constexpr auto k_slidingDampingCoefficientMember = &LinearContactMaterial::slidingDampingCoefficient_;
        using SlidingDampingCoefficientField = MemberField<&k_slidingDampingCoefficientMember>;
        inline static constexpr auto k_rollingDampingCoefficientMember = &LinearContactMaterial::rollingDampingCoefficient_;
        using RollingDampingCoefficientField = MemberField<&k_rollingDampingCoefficientMember>;
        inline static constexpr auto k_torsionalDampingCoefficientMember = &LinearContactMaterial::torsionalDampingCoefficient_;
        using TorsionalDampingCoefficientField = MemberField<&k_torsionalDampingCoefficientMember>;
        inline static constexpr auto k_slidingFrictionCoefficientMember = &LinearContactMaterial::slidingFrictionCoefficient_;
        using SlidingFrictionCoefficientField = MemberField<&k_slidingFrictionCoefficientMember>;
        inline static constexpr auto k_rollingFrictionCoefficientMember = &LinearContactMaterial::rollingFrictionCoefficient_;
        using RollingFrictionCoefficientField = MemberField<&k_rollingFrictionCoefficientMember>;
        inline static constexpr auto k_torsionalFrictionCoefficientMember = &LinearContactMaterial::torsionalFrictionCoefficient_;
        using TorsionalFrictionCoefficientField = MemberField<&k_torsionalFrictionCoefficientMember>;
        inline static constexpr auto k_dissipationCoefficientMember = &LinearContactMaterial::dissipationCoefficient_;
        using DissipationCoefficientField = MemberField<&k_dissipationCoefficientMember>;
        inline static constexpr auto k_stiffnessEnabledMember = &LinearContactMaterial::stiffnessEnabled_;
        using StiffnessEnabledField = MemberField<&k_stiffnessEnabledMember>;
        inline static constexpr auto k_dashpotDampingEnabledMember = &LinearContactMaterial::dashpotDampingEnabled_;
        using DashpotDampingEnabledField = MemberField<&k_dashpotDampingEnabledMember>;

        using Layout = DeviceLayout<FirstParticleMaterialIndexField, SecondParticleMaterialIndexField, NormalStiffnessField,
                                    SlidingStiffnessField, RollingStiffnessField, TorsionalStiffnessField,
                                    NormalDampingCoefficientField, SlidingDampingCoefficientField,
                                    RollingDampingCoefficientField, TorsionalDampingCoefficientField,
                                    SlidingFrictionCoefficientField, RollingFrictionCoefficientField,
                                    TorsionalFrictionCoefficientField, DissipationCoefficientField,
                                    StiffnessEnabledField, DashpotDampingEnabledField>;
    };
} // namespace fundem
