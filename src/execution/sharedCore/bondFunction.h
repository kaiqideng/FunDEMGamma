/// @file bondFunction.h
#pragma once

#include "math/Constants.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"

#include <cmath>

namespace fundem
{
    /// Returns the master anchor minus the slave anchor using the relative centre position [m].
    /// @param[out] masterArm World lever arm from the master centre to its anchor [m].
    /// @param[out] slaveArm World lever arm from the slave centre to its anchor [m].
    FUNDEM_MATH_HD inline Vec3 computeBondAnchorSeparation(
        Vec3& masterArm,
        Vec3& slaveArm,
        const Vec3& centerSeparation,
        const Quaternion& masterOrientation,
        const Vec3& masterLocalPosition,
        const Quaternion& slaveOrientation,
        const Vec3& slaveLocalPosition) noexcept
    {
        masterArm = rotateUnit(masterOrientation, masterLocalPosition);
        slaveArm = rotateUnit(slaveOrientation, slaveLocalPosition);
        return centerSeparation + (masterArm - slaveArm);
    }

    /// Computes the undamaged force on the master [N], section torque and signed endpoint couples [N·m].
    /// Displacement is positive in tension. Endpoint couples exclude r × F.
    /// @param[out] force Undamaged world force on the master [N].
    /// @param[out] sectionTorque Direct bending and torsion torque on the master section [N·m].
    /// @param[out] masterEndpointTorque Master couple about its anchor [N·m].
    /// @param[out] slaveEndpointTorque Slave couple about its anchor [N·m].
    /// @param[out] bondAxis Unit direction from the slave anchor to the master anchor.
    /// @param[out] axialDisplacement Signed extension relative to the reference length [m].
    /// @param[out] axialEnergy Energy stored in axial deformation [J].
    /// @param[out] shearEnergy Energy stored in shear [J].
    /// @param[out] bendingEnergy Energy stored in bending [J].
    /// @param[out] torsionalEnergy Energy stored in twist [J].
    /// @param[in] anchorSeparation World vector from the slave anchor to the master anchor [m].
    FUNDEM_MATH_HD inline void computeBondForceAndTorques(
        Vec3& force,
        Vec3& sectionTorque,
        Vec3& masterEndpointTorque,
        Vec3& slaveEndpointTorque,
        Vec3& bondAxis,
        Real& axialDisplacement,
        Real& axialEnergy,
        Real& shearEnergy,
        Real& bendingEnergy,
        Real& torsionalEnergy,
        const Vec3& anchorSeparation,
        const Vec3& centerSeparation,
        const Vec3& masterNormal,
        const Vec3& masterTangent1,
        const Vec3& masterTangent2,
        const Vec3& slaveNormal,
        const Vec3& slaveTangent1,
        const Vec3& slaveTangent2,
        Real referenceLength,
        Real axialStiffness,
        Real shearStiffness,
        Real bendingStiffness,
        Real torsionalStiffness,
        bool masterPrecedesSlave) noexcept
    {
        const Real anchorDistance = norm(anchorSeparation);
        const Vec3 normalDifference = slaveNormal - masterNormal;
        Real inverseAnchorDistance = 0;
        if (anchorDistance > 0)
        {
            inverseAnchorDistance = 1 / anchorDistance;
            bondAxis = anchorSeparation / anchorDistance;
        }
        else
        {
            // Coincident anchors use the minimum-energy shear axis. Equal normals permit any unit axis.
            const Real normalDifferenceLength = norm(normalDifference);
            if (normalDifferenceLength > 0)
            {
                bondAxis = normalDifference / normalDifferenceLength;
            }
            else
            {
                // Equal normals leave the axis free. Both tie breakers reverse when the endpoints are exchanged.
                const Real centerDistance = norm(centerSeparation);
                if (centerDistance > 0)
                {
                    bondAxis = centerSeparation / centerDistance;
                }
                else
                {
                    bondAxis = masterPrecedesSlave ? -masterNormal : masterNormal;
                }
            }
        }
        axialDisplacement = anchorDistance - referenceLength;

        const Real coefficientB1 = axialStiffness;
        const Real coefficientB2 = shearStiffness * referenceLength * referenceLength;
        const Real coefficientB3 = bendingStiffness - 0.25 * coefficientB2 - 0.5 * torsionalStiffness;
        const Real coefficientB4 = torsionalStiffness;

        const Real normalSumSquared = normSquared(masterNormal + slaveNormal);
        axialEnergy = 0.5 * coefficientB1 * axialDisplacement * axialDisplacement;
        shearEnergy = 0.5 * coefficientB2 * normSquared(0.5 * normalDifference - bondAxis);
        bendingEnergy = 0.5 * bendingStiffness * normalSumSquared;
        const Real twistMeasure = normSquared(masterTangent1 - slaveTangent1)
                                + normSquared(masterTangent2 - slaveTangent2) - normalSumSquared;
        torsionalEnergy = 0.25 * coefficientB4 * detail::max(0, twistMeasure);

        const Vec3 transverseNormal = normalDifference - dot(normalDifference, bondAxis) * bondAxis;
        force = -(coefficientB1 * axialDisplacement) * bondAxis
              + (0.5 * inverseAnchorDistance * coefficientB2) * transverseNormal;
        const Vec3 bendingCouple = cross(slaveNormal, masterNormal);
        const Vec3 twistingCouple = cross(slaveTangent1, masterTangent1) + cross(slaveTangent2, masterTangent2);
        sectionTorque = coefficientB3 * bendingCouple - (0.5 * coefficientB4) * twistingCouple;
        masterEndpointTorque = (0.5 * coefficientB2) * cross(bondAxis, masterNormal) + sectionTorque;
        slaveEndpointTorque = -(0.5 * coefficientB2) * cross(bondAxis, slaveNormal) - sectionTorque;
    }

    /// Tests the strength of the circular section under the undamaged force and bending/torsion torque.
    /// @param[out] axialStress Axial stress, positive in tension [Pa].
    /// @param[out] bendingStress Peak tensile stress from bending [Pa].
    /// @param[out] shearStress Shear stress from transverse force and torsion [Pa].
    /// @param[in] bondAxis Unit bond direction, oriented from slave to master.
    FUNDEM_MATH_HD inline bool isBondStrengthReached(
        Real& axialStress,
        Real& bendingStress,
        Real& shearStress,
        const Vec3& force,
        const Vec3& sectionTorque,
        const Vec3& bondAxis,
        Real crossSectionArea,
        bool softeningEnabled,
        Real tensileStrength,
        Real cohesion,
        Real internalFrictionCoefficient) noexcept
    {
        // Fracture requires the caller to supply positive area and tensile strength.
        // Positive area gives positive section moments.
        const Real radius = detail::sqrt(crossSectionArea / k_pi);
        const Real secondMomentOfArea = crossSectionArea * radius * radius / 4;
        const Real polarMomentOfArea = 2 * secondMomentOfArea;
        const Real normalForce = dot(force, bondAxis);
        const Real twistingTorque = dot(sectionTorque, bondAxis);
        axialStress = -normalForce / crossSectionArea;
        bendingStress = norm(sectionTorque - twistingTorque * bondAxis) * radius / secondMomentOfArea;
        shearStress = norm(force - normalForce * bondAxis) / crossSectionArea +
                      detail::abs(twistingTorque) * radius / polarMomentOfArea;
        const Real normalStress = axialStress + bendingStress;
        const Real shearStrength = cohesion - internalFrictionCoefficient * normalStress;
        if (shearStrength <= 0)
        {
            return true;
        }
        if (!softeningEnabled)
        {
            return normalStress > tensileStrength || shearStress > shearStrength;
        }
        const Real tensileRatio = detail::max(0, normalStress) / tensileStrength;
        const Real shearRatio = shearStress / shearStrength;
        return tensileRatio * tensileRatio + shearRatio * shearRatio >= 1;
    }

    /// Updates irreversible bond damage from the trial loads for brittle fracture or stiffness softening.
    /// @param[in,out] damage Irreversible damage factor from zero to one.
    /// @param[in,out] damageStarted Whether the section has previously reached its strength criterion.
    /// @param[in,out] onsetEffectiveStress Effective stress recorded at damage onset [Pa].
    /// @param[in,out] onsetEffectiveDisplacement Effective opening recorded at damage onset [m].
    /// @param[in,out] maximumEffectiveDisplacement Greatest effective displacement since onset [m].
    /// @param[in,out] failureEffectiveDisplacement Effective displacement for complete failure [m].
    /// @param[in,out] criticalEnergyReleaseRate Mixed-mode fracture energy per unit area frozen at onset [J/m²].
    /// @param[in] bondAxis Unit bond direction, oriented from slave to master.
    FUNDEM_MATH_HD inline void updateBondDamage(
        Real& damage,
        bool& damageStarted,
        Real& onsetEffectiveStress,
        Real& onsetEffectiveDisplacement,
        Real& maximumEffectiveDisplacement,
        Real& failureEffectiveDisplacement,
        Real& criticalEnergyReleaseRate,
        const Vec3& force,
        const Vec3& sectionTorque,
        const Vec3& bondAxis,
        Real axialEnergy,
        Real shearEnergy,
        Real bendingEnergy,
        Real torsionalEnergy,
        Real crossSectionArea,
        bool softeningEnabled,
        Real tensileStrength,
        Real cohesion,
        Real internalFrictionCoefficient,
        Real modeICriticalEnergy,
        Real modeIICriticalEnergy,
        Real modeMixityExponent) noexcept
    {
        if (damage >= 1)
        {
            damage = 1;
            return;
        }

        Real axialStress, bendingStress, shearStress;
        const bool reachesStrength = isBondStrengthReached(
            axialStress, bendingStress, shearStress,
            force, sectionTorque, bondAxis, crossSectionArea,
            softeningEnabled, tensileStrength, cohesion, internalFrictionCoefficient);
        if (!softeningEnabled || (modeICriticalEnergy <= 0 && modeIICriticalEnergy <= 0))
        {
            if (reachesStrength)
            {
                damageStarted = true;
                damage = 1;
            }
            return;
        }
        if (!damageStarted && !reachesStrength)
        {
            return;
        }

        const Real openingStress = detail::max(0, axialStress) + bendingStress;
        const Real openingEnergy = (axialStress > 0 ? detail::max(0, axialEnergy) : 0) + detail::max(0, bendingEnergy);
        const Real shearingEnergy = detail::max(0, shearEnergy) + detail::max(0, torsionalEnergy);
        // The caller supplies positive area for fracture. Each active mode below has positive driving stress.
        const Real openingDisplacement = openingStress > 0 ? 2 * openingEnergy / (crossSectionArea * openingStress) : 0;
        const Real shearDisplacement = shearStress > 0 ? 2 * shearingEnergy / (crossSectionArea * shearStress) : 0;
        const Real effectiveDisplacement = norm({openingDisplacement, shearDisplacement, 0});

        if (!damageStarted)
        {
            // Freeze the trial stress, displacement and mode mix at the end of the first step that reaches strength.
            damageStarted = true;
            onsetEffectiveStress = norm({openingStress, shearStress, 0});
            onsetEffectiveDisplacement = effectiveDisplacement;
            maximumEffectiveDisplacement = effectiveDisplacement;

            criticalEnergyReleaseRate = 0;
            const Real energyScale = detail::max(openingEnergy, shearingEnergy);
            if (energyScale > 0)
            {
                const Real openingWeight = openingEnergy / energyScale;
                const Real shearingWeight = shearingEnergy / energyScale;
                // At least one normalized weight is one.
                const Real modeIIFraction = shearingWeight / (openingWeight + shearingWeight);
                criticalEnergyReleaseRate = modeICriticalEnergy +
                    (modeIICriticalEnergy - modeICriticalEnergy) * ::pow(modeIIFraction, modeMixityExponent);
            }
            if (criticalEnergyReleaseRate <= 0 || effectiveDisplacement <= 0)
            {
                failureEffectiveDisplacement = 0;
                damage = 1;
                return;
            }
            // Positive displacement requires a positive opening or shear stress, so onsetEffectiveStress is positive.
            failureEffectiveDisplacement = 2 * (criticalEnergyReleaseRate / onsetEffectiveStress);
            if (failureEffectiveDisplacement <= onsetEffectiveDisplacement)
            {
                damage = 1;
                return;
            }
        }

        maximumEffectiveDisplacement = detail::max(maximumEffectiveDisplacement, effectiveDisplacement);
        if (maximumEffectiveDisplacement >= failureEffectiveDisplacement)
        {
            damage = 1;
        }
        else if (maximumEffectiveDisplacement > onsetEffectiveDisplacement)
        {
            // Failure > maximum > onset >= 0 gives positive divisors and a positive softening interval.
            const Real updatedDamage = (1 - onsetEffectiveDisplacement / maximumEffectiveDisplacement) /
                                       (1 - onsetEffectiveDisplacement / failureEffectiveDisplacement);
            damage = detail::max(damage, updatedDamage);
        }
    }

    /// Zeros the force, section torque and four elastic energies stored for a broken bond.
    FUNDEM_MATH_HD inline void clearBondResponse(
        Vec3& force,
        Vec3& sectionTorque,
        Real& axialEnergy,
        Real& shearEnergy,
        Real& bendingEnergy,
        Real& torsionalEnergy) noexcept
    {
        force = sectionTorque = Vec3::zero();
        axialEnergy = shearEnergy = bendingEnergy = torsionalEnergy = 0;
    }

    /// Applies damage to the trial loads before the caller adds the force lever arms.
    /// @param[in,out] force Trial and damaged world force on the master [N].
    /// @param[in,out] sectionTorque Trial and damaged section torque [N·m].
    /// @param[in,out] masterEndpointTorque Trial and damaged master anchor couple [N·m].
    /// @param[in,out] slaveEndpointTorque Trial and damaged slave anchor couple [N·m].
    /// @param[in,out] axialEnergy Trial and retained axial energy [J].
    /// @param[in,out] shearEnergy Trial and retained shear energy [J].
    /// @param[in,out] bendingEnergy Trial and retained bending energy [J].
    /// @param[in,out] torsionalEnergy Trial and retained torsional energy [J].
    /// @param[in] bondAxis Unit bond direction, oriented from slave to master.
    FUNDEM_MATH_HD inline void applyBondDamageToResponse(
        Vec3& force,
        Vec3& sectionTorque,
        Vec3& masterEndpointTorque,
        Vec3& slaveEndpointTorque,
        Real& axialEnergy,
        Real& shearEnergy,
        Real& bendingEnergy,
        Real& torsionalEnergy,
        const Vec3& bondAxis,
        Real axialDisplacement,
        Real axialStiffness,
        Real damage) noexcept
    {
        if (damage == 0)
        {
            return;
        }
        if (damage >= 1)
        {
            clearBondResponse(force, sectionTorque, axialEnergy, shearEnergy, bendingEnergy, torsionalEnergy);
            masterEndpointTorque = slaveEndpointTorque = Vec3::zero();
            return;
        }

        const Real retainedFraction = 1 - damage;
        force *= retainedFraction;
        sectionTorque *= retainedFraction;
        masterEndpointTorque *= retainedFraction;
        slaveEndpointTorque *= retainedFraction;
        shearEnergy *= retainedFraction;
        bendingEnergy *= retainedFraction;
        torsionalEnergy *= retainedFraction;
        if (axialDisplacement < 0)
        {
            // A partially damaged bond retains its full axial compression stiffness.
            force -= (damage * axialStiffness * axialDisplacement) * bondAxis;
        }
        else
        {
            axialEnergy *= retainedFraction;
        }
    }
} // namespace fundem
