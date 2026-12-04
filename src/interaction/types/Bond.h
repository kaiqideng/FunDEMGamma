/// @file Bond.h
#pragma once

#include "data/DeviceLayout.h"
#include "material/storage/BondMaterialStorage.h"
#include "math/Constants.h"
#include "math/Vec3.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

namespace fundem
{
    class RigidBody;

    /// Stores the reference geometry, current loads and damage history of one persistent particle bond.
    /// Host setters validate their arguments before committing changes. An invalid argument throws std::invalid_argument.
    class Bond
    {
    public:
        /// Identifies the master and slave particle tables, in that order.
        enum class PairType : unsigned char
        {
            Unassigned, SphereSphere, SphereLevelSet, LevelSetLevelSet
        };

        /// Returns whether the bond has an assigned particle pair and a nonnegative material index.
        FUNDEM_MATH_HD constexpr bool isValid() const noexcept
        {
            return pairType_ != PairType::Unassigned && bondMaterialIndex_ >= 0;
        }

        /// Returns the particle tables addressed by the ordered indices.
        FUNDEM_MATH_HD constexpr PairType pairType() const noexcept
        {
            return pairType_;
        }
        /// Returns the row in the master particle table.
        FUNDEM_MATH_HD constexpr int masterParticleIndex() const noexcept
        {
            return masterParticleIndex_;
        }
        /// Returns the row in the slave particle table.
        FUNDEM_MATH_HD constexpr int slaveParticleIndex() const noexcept
        {
            return slaveParticleIndex_;
        }
        /// Returns whether the master precedes the slave by particle type and original row at binding.
        FUNDEM_MATH_HD constexpr bool isMasterFirstInPairOrder() const noexcept
        {
            return masterPrecedesSlave_;
        }
        /// Returns the row in the bond material table.
        FUNDEM_MATH_HD constexpr int bondMaterialIndex() const noexcept
        {
            return bondMaterialIndex_;
        }
        /// Returns the world midpoint of the undeformed bond [m].
        FUNDEM_MATH_HD constexpr const Vec3& referenceMidpoint() const noexcept
        {
            return referenceMidpoint_;
        }
        /// Returns the reference unit world normal directed from slave to master.
        FUNDEM_MATH_HD constexpr const Vec3& referenceNormal() const noexcept
        {
            return referenceNormal_;
        }
        /// Returns the undeformed distance between the bond endpoints [m].
        FUNDEM_MATH_HD constexpr Real referenceLength() const noexcept
        {
            return referenceLength_;
        }
        /// Returns the nominal cross-sectional area [m²].
        FUNDEM_MATH_HD constexpr Real crossSectionArea() const noexcept
        {
            return crossSectionArea_;
        }
        /// Returns the undeformed master endpoint in master body coordinates [m].
        FUNDEM_MATH_HD constexpr const Vec3& masterEndpointLocalPosition() const noexcept
        {
            return masterEndpointLocalPosition_;
        }
        /// Returns the inward endpoint normal in master body coordinates.
        FUNDEM_MATH_HD constexpr const Vec3& masterEndpointLocalNormal() const noexcept
        {
            return masterEndpointLocalNormal_;
        }
        /// Returns the first reference tangent in master body coordinates.
        FUNDEM_MATH_HD constexpr const Vec3& masterEndpointLocalTangent1() const noexcept
        {
            return masterEndpointLocalTangent1_;
        }
        /// Returns the second reference tangent in master body coordinates.
        FUNDEM_MATH_HD constexpr const Vec3& masterEndpointLocalTangent2() const noexcept
        {
            return masterEndpointLocalTangent2_;
        }
        /// Returns the undeformed slave endpoint in slave body coordinates [m].
        FUNDEM_MATH_HD constexpr const Vec3& slaveEndpointLocalPosition() const noexcept
        {
            return slaveEndpointLocalPosition_;
        }
        /// Returns the inward endpoint normal in slave body coordinates.
        FUNDEM_MATH_HD constexpr const Vec3& slaveEndpointLocalNormal() const noexcept
        {
            return slaveEndpointLocalNormal_;
        }
        /// Returns the first reference tangent in slave body coordinates.
        FUNDEM_MATH_HD constexpr const Vec3& slaveEndpointLocalTangent1() const noexcept
        {
            return slaveEndpointLocalTangent1_;
        }
        /// Returns the second reference tangent in slave body coordinates.
        FUNDEM_MATH_HD constexpr const Vec3& slaveEndpointLocalTangent2() const noexcept
        {
            return slaveEndpointLocalTangent2_;
        }
        /// Returns the undamaged axial stiffness [N/m].
        FUNDEM_MATH_HD constexpr Real axialStiffness() const noexcept
        {
            return axialStiffness_;
        }
        /// Returns the undamaged transverse stiffness [N/m].
        FUNDEM_MATH_HD constexpr Real shearStiffness() const noexcept
        {
            return shearStiffness_;
        }
        /// Returns the undamaged bending stiffness [N·m/rad].
        FUNDEM_MATH_HD constexpr Real bendingStiffness() const noexcept
        {
            return bendingStiffness_;
        }
        /// Returns the undamaged torsional stiffness [N·m/rad].
        FUNDEM_MATH_HD constexpr Real torsionalStiffness() const noexcept
        {
            return torsionalStiffness_;
        }
        /// Returns the world midpoint of the anchors from the last force evaluation [m].
        FUNDEM_MATH_HD constexpr const Vec3& point() const noexcept
        {
            return point_;
        }
        /// Returns the world normal from slave to master used in the last force evaluation.
        FUNDEM_MATH_HD constexpr const Vec3& normal() const noexcept
        {
            return normal_;
        }
        /// Returns the world force applied to the master [N].
        FUNDEM_MATH_HD constexpr const Vec3& force() const noexcept
        {
            return force_;
        }
        /// Returns the direct bending and torsional torque on the master at the bond point [N·m].
        FUNDEM_MATH_HD constexpr const Vec3& sectionTorque() const noexcept
        {
            return sectionTorque_;
        }
        /// Returns the stored axial elastic energy [J].
        FUNDEM_MATH_HD constexpr Real axialElasticEnergy() const noexcept
        {
            return axialElasticEnergy_;
        }
        /// Returns the stored shear elastic energy [J].
        FUNDEM_MATH_HD constexpr Real shearElasticEnergy() const noexcept
        {
            return shearElasticEnergy_;
        }
        /// Returns the stored bending elastic energy [J].
        FUNDEM_MATH_HD constexpr Real bendingElasticEnergy() const noexcept
        {
            return bendingElasticEnergy_;
        }
        /// Returns the stored torsional elastic energy [J].
        FUNDEM_MATH_HD constexpr Real torsionalElasticEnergy() const noexcept
        {
            return torsionalElasticEnergy_;
        }
        /// Returns the damage from zero (intact) to one (broken).
        FUNDEM_MATH_HD constexpr Real damageFactor() const noexcept
        {
            return damageFactor_;
        }
        /// Returns the whether the damage initiation threshold has been reached.
        FUNDEM_MATH_HD constexpr bool hasDamageStarted() const noexcept
        {
            return damageStarted_;
        }
        /// Returns the effective section stress at damage initiation [Pa].
        FUNDEM_MATH_HD constexpr Real onsetEffectiveStress() const noexcept
        {
            return onsetEffectiveStress_;
        }
        /// Returns the effective separation at damage initiation [m].
        FUNDEM_MATH_HD constexpr Real onsetEffectiveDisplacement() const noexcept
        {
            return onsetEffectiveDisplacement_;
        }
        /// Returns the largest effective separation since damage initiation [m].
        FUNDEM_MATH_HD constexpr Real maximumEffectiveDisplacement() const noexcept
        {
            return maximumEffectiveDisplacement_;
        }
        /// Returns the effective separation at rupture on the onset loading path [m].
        FUNDEM_MATH_HD constexpr Real failureEffectiveDisplacement() const noexcept
        {
            return failureEffectiveDisplacement_;
        }
        /// Returns the mixed-mode critical energy release rate fixed at damage initiation [J/m²].
        FUNDEM_MATH_HD constexpr Real mixedModeCriticalEnergyReleaseRate() const noexcept
        {
            return mixedModeCriticalEnergyReleaseRate_;
        }

        /// Builds the local endpoints from finite particle positions and unit orientations.
        /// @param spheres Host sphere table containing both particles.
        /// @param referenceMidpoint World midpoint of the undeformed bond [m].
        /// @param referenceNormal Nonzero world direction from the slave toward the master.
        /// @param masterParticleIndex Master sphere row.
        /// @param slaveParticleIndex Slave sphere row.
        /// @throws std::out_of_range if either particle row is missing.
        /// @throws std::invalid_argument for a same-table self-bond or invalid geometry or pose.
        void setParticlePair(
            const SphereStorage& spheres,
            const Vec3& referenceMidpoint,
            const Vec3& referenceNormal,
            int masterParticleIndex,
            int slaveParticleIndex);
        /// Builds both endpoints from the ordered level-set particle rows and the supplied world bond geometry.
        void setParticlePair(
            const LevelSetParticleStorage& levelSetParticles,
            const Vec3& referenceMidpoint,
            const Vec3& referenceNormal,
            int masterParticleIndex,
            int slaveParticleIndex);
        /// Builds a mixed bond with the master in the sphere table and the slave in the level-set table.
        void setParticlePair(
            const SphereStorage& spheres,
            const LevelSetParticleStorage& levelSetParticles,
            const Vec3& referenceMidpoint,
            const Vec3& referenceNormal,
            int masterParticleIndex,
            int slaveParticleIndex);

        /// Assigns the material index and section area together. Fracture requires a valid material and positive area.
        void setBondMaterialIndexAndCrossSectionArea(
            const BondMaterial& bondMaterial,
            int bondMaterialIndex,
            Real crossSectionArea);
        /// Sets the world midpoint [m]. Call setParticlePair to rebuild the local endpoints after a direct edit.
        void setReferenceMidpoint(const Vec3& referenceMidpoint);
        /// Normalizes a finite, nonzero world direction from slave to master. Call setParticlePair to rebuild the local endpoints.
        void setReferenceNormal(const Vec3& referenceNormal);
        /// Updates the finite, nonnegative undeformed length [m] and shifts paired anchors along their local normals.
        void setReferenceLength(Real referenceLength);

        /// Assigns the four finite, nonnegative undamaged stiffnesses and retains the current material binding and geometry.
        /// @param axialStiffness Axial stiffness [N/m].
        /// @param shearStiffness Transverse stiffness [N/m].
        /// @param bendingStiffness Bending stiffness [N·m/rad].
        /// @param torsionalStiffness Torsional stiffness [N·m/rad].
        void setStiffness(Real axialStiffness, Real shearStiffness, Real bendingStiffness, Real torsionalStiffness);
        /// Sets the area, length and four beam stiffnesses using the currently bound material.
        /// Returns with the bond unchanged if the bound material row is unavailable.
        /// @param bondMaterialStorage Host table supplying the positive Young's modulus and Poisson's ratio in (-1, 0.5).
        /// @param crossSectionRadius Positive radius of the circular section [m].
        /// @param referenceLength Positive undeformed endpoint separation [m].
        void setBeamStiffness(
            const BondMaterialStorage& bondMaterialStorage,
            Real crossSectionRadius,
            Real referenceLength);

        /// Sets the world force applied to the master [N].
        void setForce(const Vec3& force);
        /// Sets the direct bending and torsional torque on the master at the bond point [N·m].
        void setSectionTorque(const Vec3& sectionTorque);
        /// Sets the stored axial elastic energy [J].
        void setAxialElasticEnergy(Real axialElasticEnergy);
        /// Sets the stored shear elastic energy [J].
        void setShearElasticEnergy(Real shearElasticEnergy);
        /// Sets the stored bending elastic energy [J].
        void setBendingElasticEnergy(Real bendingElasticEnergy);
        /// Sets the stored torsional elastic energy [J].
        void setTorsionalElasticEnergy(Real torsionalElasticEnergy);

    private:
        /// Stores the pair and converts its reference geometry into the two body frames.
        void assignParticlePair(
            const RigidBody& masterParticle,
            const RigidBody& slaveParticle,
            const Vec3& referenceMidpoint,
            const Vec3& referenceNormal,
            PairType pairType,
            int masterParticleIndex,
            int slaveParticleIndex);

        PairType pairType_{PairType::Unassigned}; ///< Particle tables addressed by the ordered indices.
        int masterParticleIndex_{-1}; ///< Row in the master particle table.
        int slaveParticleIndex_{-1}; ///< Row in the slave particle table.
        bool masterPrecedesSlave_{false}; ///< Endpoint order at binding, by particle type and then table row.
        int bondMaterialIndex_{-1}; ///< Row in the bond material table.
        Vec3 referenceMidpoint_{0, 0, 0}; ///< World midpoint of the undeformed bond [m].
        Vec3 referenceNormal_{0, 0, 0}; ///< Reference unit world normal directed from slave to master.
        Real referenceLength_{0}; ///< Undeformed distance between the bond endpoints [m].
        Real crossSectionArea_{0}; ///< Nominal cross-sectional area [m²].
        Vec3 masterEndpointLocalPosition_{0, 0, 0}; ///< Undeformed master endpoint in master body coordinates [m].
        Vec3 masterEndpointLocalNormal_{0, 0, 0}; ///< Inward endpoint normal in master body coordinates.
        Vec3 masterEndpointLocalTangent1_{0, 0, 0}; ///< First reference tangent in master body coordinates.
        Vec3 masterEndpointLocalTangent2_{0, 0, 0}; ///< Second reference tangent in master body coordinates.
        Vec3 slaveEndpointLocalPosition_{0, 0, 0}; ///< Undeformed slave endpoint in slave body coordinates [m].
        Vec3 slaveEndpointLocalNormal_{0, 0, 0}; ///< Inward endpoint normal in slave body coordinates.
        Vec3 slaveEndpointLocalTangent1_{0, 0, 0}; ///< First reference tangent in slave body coordinates.
        Vec3 slaveEndpointLocalTangent2_{0, 0, 0}; ///< Second reference tangent in slave body coordinates.
        Real axialStiffness_{0}; ///< Undamaged axial stiffness [N/m].
        Real shearStiffness_{0}; ///< Undamaged transverse stiffness [N/m].
        Real bendingStiffness_{0}; ///< Undamaged bending stiffness [N·m/rad].
        Real torsionalStiffness_{0}; ///< Undamaged torsional stiffness [N·m/rad].
        Vec3 point_{0, 0, 0}; ///< World midpoint of the anchors from the last force evaluation [m].
        Vec3 normal_{0, 0, 0}; ///< Unit world normal used in the last force evaluation.
        Vec3 force_{0, 0, 0}; ///< World force applied to the master [N].
        Vec3 sectionTorque_{0, 0, 0}; ///< Direct bending and torsional torque on the master at the bond point [N·m].
        Real axialElasticEnergy_{0}; ///< Stored axial elastic energy [J].
        Real shearElasticEnergy_{0}; ///< Stored shear elastic energy [J].
        Real bendingElasticEnergy_{0}; ///< Stored bending elastic energy [J].
        Real torsionalElasticEnergy_{0}; ///< Stored torsional elastic energy [J].
        Real damageFactor_{0}; ///< Damage from zero (intact) to one (broken).
        bool damageStarted_{false}; ///< Whether the damage initiation threshold has been reached.
        Real onsetEffectiveStress_{0}; ///< Effective section stress at damage initiation [Pa].
        Real onsetEffectiveDisplacement_{0}; ///< Effective separation at damage initiation [m].
        Real maximumEffectiveDisplacement_{0}; ///< Largest effective separation since damage initiation [m].
        Real failureEffectiveDisplacement_{0}; ///< Effective separation at rupture on the onset loading path [m].
        Real mixedModeCriticalEnergyReleaseRate_{0}; ///< Mixed-mode critical energy release rate fixed at damage initiation [J/m²].

    public:
        inline static constexpr auto k_pairTypeMember = &Bond::pairType_;
        using PairTypeField = MemberField<&k_pairTypeMember>;
        inline static constexpr auto k_masterParticleIndexMember = &Bond::masterParticleIndex_;
        using MasterParticleIndexField = MemberField<&k_masterParticleIndexMember>;
        inline static constexpr auto k_slaveParticleIndexMember = &Bond::slaveParticleIndex_;
        using SlaveParticleIndexField = MemberField<&k_slaveParticleIndexMember>;
        inline static constexpr auto k_masterPrecedesSlaveMember = &Bond::masterPrecedesSlave_;
        using MasterPrecedesSlaveField = MemberField<&k_masterPrecedesSlaveMember>;
        inline static constexpr auto k_bondMaterialIndexMember = &Bond::bondMaterialIndex_;
        using BondMaterialIndexField = MemberField<&k_bondMaterialIndexMember>;
        inline static constexpr auto k_referenceMidpointMember = &Bond::referenceMidpoint_;
        using ReferenceMidpointField = MemberField<&k_referenceMidpointMember>;
        inline static constexpr auto k_referenceNormalMember = &Bond::referenceNormal_;
        using ReferenceNormalField = MemberField<&k_referenceNormalMember>;
        inline static constexpr auto k_referenceLengthMember = &Bond::referenceLength_;
        using ReferenceLengthField = MemberField<&k_referenceLengthMember>;
        inline static constexpr auto k_crossSectionAreaMember = &Bond::crossSectionArea_;
        using CrossSectionAreaField = MemberField<&k_crossSectionAreaMember>;
        inline static constexpr auto k_masterEndpointLocalPositionMember = &Bond::masterEndpointLocalPosition_;
        using MasterEndpointLocalPositionField = MemberField<&k_masterEndpointLocalPositionMember>;
        inline static constexpr auto k_masterEndpointLocalNormalMember = &Bond::masterEndpointLocalNormal_;
        using MasterEndpointLocalNormalField = MemberField<&k_masterEndpointLocalNormalMember>;
        inline static constexpr auto k_masterEndpointLocalTangent1Member = &Bond::masterEndpointLocalTangent1_;
        using MasterEndpointLocalTangent1Field = MemberField<&k_masterEndpointLocalTangent1Member>;
        inline static constexpr auto k_masterEndpointLocalTangent2Member = &Bond::masterEndpointLocalTangent2_;
        using MasterEndpointLocalTangent2Field = MemberField<&k_masterEndpointLocalTangent2Member>;
        inline static constexpr auto k_slaveEndpointLocalPositionMember = &Bond::slaveEndpointLocalPosition_;
        using SlaveEndpointLocalPositionField = MemberField<&k_slaveEndpointLocalPositionMember>;
        inline static constexpr auto k_slaveEndpointLocalNormalMember = &Bond::slaveEndpointLocalNormal_;
        using SlaveEndpointLocalNormalField = MemberField<&k_slaveEndpointLocalNormalMember>;
        inline static constexpr auto k_slaveEndpointLocalTangent1Member = &Bond::slaveEndpointLocalTangent1_;
        using SlaveEndpointLocalTangent1Field = MemberField<&k_slaveEndpointLocalTangent1Member>;
        inline static constexpr auto k_slaveEndpointLocalTangent2Member = &Bond::slaveEndpointLocalTangent2_;
        using SlaveEndpointLocalTangent2Field = MemberField<&k_slaveEndpointLocalTangent2Member>;
        inline static constexpr auto k_axialStiffnessMember = &Bond::axialStiffness_;
        using AxialStiffnessField = MemberField<&k_axialStiffnessMember>;
        inline static constexpr auto k_shearStiffnessMember = &Bond::shearStiffness_;
        using ShearStiffnessField = MemberField<&k_shearStiffnessMember>;
        inline static constexpr auto k_bendingStiffnessMember = &Bond::bendingStiffness_;
        using BendingStiffnessField = MemberField<&k_bendingStiffnessMember>;
        inline static constexpr auto k_torsionalStiffnessMember = &Bond::torsionalStiffness_;
        using TorsionalStiffnessField = MemberField<&k_torsionalStiffnessMember>;
        inline static constexpr auto k_pointMember = &Bond::point_;
        using PointField = MemberField<&k_pointMember>;
        inline static constexpr auto k_normalMember = &Bond::normal_;
        using NormalField = MemberField<&k_normalMember>;
        inline static constexpr auto k_forceMember = &Bond::force_;
        using ForceField = MemberField<&k_forceMember>;
        inline static constexpr auto k_sectionTorqueMember = &Bond::sectionTorque_;
        using SectionTorqueField = MemberField<&k_sectionTorqueMember>;
        inline static constexpr auto k_axialElasticEnergyMember = &Bond::axialElasticEnergy_;
        using AxialElasticEnergyField = MemberField<&k_axialElasticEnergyMember>;
        inline static constexpr auto k_shearElasticEnergyMember = &Bond::shearElasticEnergy_;
        using ShearElasticEnergyField = MemberField<&k_shearElasticEnergyMember>;
        inline static constexpr auto k_bendingElasticEnergyMember = &Bond::bendingElasticEnergy_;
        using BendingElasticEnergyField = MemberField<&k_bendingElasticEnergyMember>;
        inline static constexpr auto k_torsionalElasticEnergyMember = &Bond::torsionalElasticEnergy_;
        using TorsionalElasticEnergyField = MemberField<&k_torsionalElasticEnergyMember>;
        inline static constexpr auto k_damageFactorMember = &Bond::damageFactor_;
        using DamageFactorField = MemberField<&k_damageFactorMember>;
        inline static constexpr auto k_damageStartedMember = &Bond::damageStarted_;
        using DamageStartedField = MemberField<&k_damageStartedMember>;
        inline static constexpr auto k_onsetEffectiveStressMember = &Bond::onsetEffectiveStress_;
        using OnsetEffectiveStressField = MemberField<&k_onsetEffectiveStressMember>;
        inline static constexpr auto k_onsetEffectiveDisplacementMember = &Bond::onsetEffectiveDisplacement_;
        using OnsetEffectiveDisplacementField = MemberField<&k_onsetEffectiveDisplacementMember>;
        inline static constexpr auto k_maximumEffectiveDisplacementMember = &Bond::maximumEffectiveDisplacement_;
        using MaximumEffectiveDisplacementField = MemberField<&k_maximumEffectiveDisplacementMember>;
        inline static constexpr auto k_failureEffectiveDisplacementMember = &Bond::failureEffectiveDisplacement_;
        using FailureEffectiveDisplacementField = MemberField<&k_failureEffectiveDisplacementMember>;
        inline static constexpr auto k_mixedModeCriticalEnergyReleaseRateMember = &Bond::mixedModeCriticalEnergyReleaseRate_;
        using MixedModeCriticalEnergyReleaseRateField = MemberField<&k_mixedModeCriticalEnergyReleaseRateMember>;

        using Layout = DeviceLayout<
            PairTypeField, MasterParticleIndexField, SlaveParticleIndexField, MasterPrecedesSlaveField, BondMaterialIndexField,
            ReferenceMidpointField, ReferenceNormalField, ReferenceLengthField, CrossSectionAreaField,
            MasterEndpointLocalPositionField, MasterEndpointLocalNormalField,
            MasterEndpointLocalTangent1Field, MasterEndpointLocalTangent2Field,
            SlaveEndpointLocalPositionField, SlaveEndpointLocalNormalField,
            SlaveEndpointLocalTangent1Field, SlaveEndpointLocalTangent2Field,
            AxialStiffnessField, ShearStiffnessField, BendingStiffnessField, TorsionalStiffnessField,
            PointField, NormalField, ForceField, SectionTorqueField, AxialElasticEnergyField, ShearElasticEnergyField,
            BendingElasticEnergyField, TorsionalElasticEnergyField, DamageFactorField, DamageStartedField,
            OnsetEffectiveStressField, OnsetEffectiveDisplacementField,
            MaximumEffectiveDisplacementField, FailureEffectiveDisplacementField, MixedModeCriticalEnergyReleaseRateField>;
    };
} // namespace fundem
