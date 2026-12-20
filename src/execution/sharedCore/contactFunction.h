/// @file contactFunction.h
#pragma once

#include "math/Constants.h"
#include "math/Vec3.h"

namespace fundem
{
    namespace detail
    {
        /// Returns the inverse of the summed elastic compliances.
        FUNDEM_MATH_HD inline Real computeCombinedContactModulus(
            Real firstYoungModulus,
            Real firstWeight,
            Real secondYoungModulus,
            Real secondWeight) noexcept
        {
            // ParticleMaterial::isValid requires E > 0 and -1 < nu < 0.5.
            // Both Hertz-Mindlin weights and the summed compliance are positive.
            return 1 / (firstWeight / firstYoungModulus + secondWeight / secondYoungModulus);
        }

        /// Returns the dashpot coefficient from dissipation, effective mass and spring stiffness [kg/s].
        FUNDEM_MATH_HD inline Real computeContactDashpot(Real dissipation, Real mass, Real stiffness) noexcept
        {
            if (dissipation == 0)
            {
                return 0;
            }
            return 2 * dissipation * sqrt(mass * stiffness);
        }

        /// Adds as much dashpot force as the Coulomb limit permits after the elastic radial return.
        FUNDEM_MATH_HD inline Vec3 limitContactDamping(
            const Vec3& elasticForce,
            const Vec3& projectedVelocity,
            Real damping,
            Real frictionLimit) noexcept
        {
            if (damping == 0)
            {
                return elasticForce;
            }
            const Vec3 trialForce = elasticForce - damping * projectedVelocity;
            if (norm(trialForce) <= frictionLimit)
            {
                return trialForce;
            }

            // Intersect the damping direction with the Coulomb circle.
            const Vec3 dampingDirection = normalizedOrZero(-projectedVelocity, 0);
            const Real alongDamping = dot(elasticForce, dampingDirection);
            const Real radialGap = max(0, frictionLimit * frictionLimit - normSquared(elasticForce));
            const Real root = sqrt(alongDamping * alongDamping + radialGap);
            // The quotient branch adds a positive projection to a nonnegative root.
            const Real admissibleStep = alongDamping > 0 ? radialGap / (root + alongDamping) : root - alongDamping;
            return elasticForce + admissibleStep * dampingDirection;
        }

        /// Carries a sliding or rolling spring into the new tangent plane at its stored length.
        FUNDEM_MATH_HD inline Vec3 projectTangentSpring(const Vec3& deformation, const Vec3& normal) noexcept
        {
            const Real normalComponent = dot(deformation, normal);
            if (normalComponent == 0)
            {
                return deformation;
            }

            const Real springLength = norm(deformation);
            const Real tangentTolerance = k_defaultTolerance * springLength;
            Vec3 tangentDirection = cross(normal, cross(deformation, normal));
            if (normSquared(tangentDirection) <= tangentTolerance * tangentTolerance)
            {
                // A parallel spring needs a deterministic tangent with the same reversal symmetry.
                const Vec3 referenceAxis = abs(normal.x) < abs(normal.y) ? Vec3::unitX() : Vec3::unitY();
                tangentDirection = cross(referenceAxis, normal);
                if (normalComponent < 0)
                {
                    tangentDirection = -tangentDirection;
                }
            }
            // The projection has positive length, or the fallback crosses the unit normal with a nonparallel axis.
            tangentDirection /= norm(tangentDirection);
            return springLength * tangentDirection;
        }

        /// Updates a spring whose history and velocity have already been projected onto its permitted directions.
        /// @param[in,out] deformation Stored elastic displacement along the permitted directions [m].
        FUNDEM_MATH_HD inline Vec3 updateFrictionSpring(
            Vec3& deformation,
            const Vec3& projectedVelocity,
            Real stiffness,
            Real damping,
            Real frictionLimit,
            Real timeStep) noexcept
        {
            if (frictionLimit <= 0)
            {
                deformation = Vec3::zero();
                return Vec3::zero();
            }
            Vec3 elasticForce{};
            if (stiffness > 0)
            {
                const Vec3 trialDeformation = deformation + projectedVelocity * timeStep;
                elasticForce = -stiffness * trialDeformation;
                if (norm(elasticForce) > frictionLimit)
                {
                    elasticForce = -frictionLimit * normalizedOrZero(trialDeformation, 0);
                    // Only a positive stiffness enters this spring branch.
                    deformation = -elasticForce / stiffness;
                }
                else
                {
                    deformation = trialDeformation;
                }
            }
            else
            {
                deformation = Vec3::zero();
            }
            return limitContactDamping(elasticForce, projectedVelocity, damping, frictionLimit);
        }

    } // namespace detail

    /// Returns the torque about the particle centre from a force at a world-space lever arm and a direct torque [N·m].
    FUNDEM_MATH_HD constexpr Vec3 computeTorqueAtParticleCenter(
        const Vec3& leverArm,
        const Vec3& force,
        const Vec3& directTorque) noexcept
    {
        return cross(leverArm, force) + directTorque;
    }

    /// Returns the master's velocity minus the slave's at their common world contact point [m/s].
    FUNDEM_MATH_HD inline Vec3 computeRelativeContactVelocity(
        const Vec3& contactPoint,
        const Vec3& masterPosition,
        const Vec3& masterVelocity,
        const Vec3& masterAngularVelocity,
        const Vec3& slavePosition,
        const Vec3& slaveVelocity,
        const Vec3& slaveAngularVelocity) noexcept
    {
        const Vec3 relativeCenterVelocity = masterVelocity - slaveVelocity;
        const Vec3 masterRotationVelocity = cross(masterAngularVelocity, contactPoint - masterPosition);
        const Vec3 slaveRotationVelocity = cross(slaveAngularVelocity, contactPoint - slavePosition);
        return relativeCenterVelocity + (masterRotationVelocity - slaveRotationVelocity);
    }

    /// Computes Hertz normal secant and Mindlin tangential stiffnesses [N/m].
    /// In the Hertz model, rolling and torsion use length-scaled displacements and the sliding stiffness.
    /// @param[out] normalStiffness Normal spring stiffness [N/m].
    /// @param[out] slidingStiffness Sliding spring stiffness [N/m].
    /// @param[out] rollingStiffness Rolling spring stiffness [N/m].
    /// @param[out] torsionalStiffness Torsional spring stiffness [N/m].
    FUNDEM_MATH_HD inline void computeHertzMindlinStiffness(
        Real& normalStiffness,
        Real& slidingStiffness,
        Real& rollingStiffness,
        Real& torsionalStiffness,
        Real masterYoungModulus,
        Real masterPoissonRatio,
        Real slaveYoungModulus,
        Real slavePoissonRatio,
        Real effectiveRadius,
        Real overlap) noexcept
    {
        if (overlap <= 0)
        {
            normalStiffness = slidingStiffness = rollingStiffness = torsionalStiffness = 0;
            return;
        }
        const Real contactRadius = detail::sqrt(effectiveRadius * overlap);
        const Real effectiveYoungModulus = detail::computeCombinedContactModulus(
            masterYoungModulus, (1 - masterPoissonRatio) * (1 + masterPoissonRatio),
            slaveYoungModulus, (1 - slavePoissonRatio) * (1 + slavePoissonRatio));
        const Real effectiveShearModulus = detail::computeCombinedContactModulus(
            masterYoungModulus, 2 * (1 + masterPoissonRatio) * (2 - masterPoissonRatio),
            slaveYoungModulus, 2 * (1 + slavePoissonRatio) * (2 - slavePoissonRatio));
        normalStiffness = (effectiveYoungModulus * contactRadius) * (4.0 / 3.0);
        slidingStiffness = (effectiveShearModulus * contactRadius) * 8;
        rollingStiffness = torsionalStiffness = slidingStiffness;
    }

    /// Derives the four dashpot coefficients from dissipation and effective mass [kg/s].
    /// @param[out] normalDamping Normal dashpot coefficient [kg/s].
    /// @param[out] slidingDamping Sliding dashpot coefficient [kg/s].
    /// @param[out] rollingDamping Rolling dashpot coefficient [kg/s].
    /// @param[out] torsionalDamping Torsional dashpot coefficient [kg/s].
    FUNDEM_MATH_HD inline void computeSphereContactDamping(
        Real& normalDamping,
        Real& slidingDamping,
        Real& rollingDamping,
        Real& torsionalDamping,
        bool usesHertzLaw,
        Real dissipation,
        Real effectiveMass,
        Real normalStiffness,
        Real slidingStiffness,
        Real rollingStiffness,
        Real torsionalStiffness) noexcept
    {
        // Hertz damping uses tangent normal stiffness (3/2 of the secant) and the 5/6 restitution factor.
        normalDamping = detail::computeContactDashpot(dissipation, effectiveMass, normalStiffness) *
                        (usesHertzLaw ? detail::sqrt(5.0 / 4.0) : 1);
        slidingDamping = detail::computeContactDashpot(dissipation, effectiveMass, slidingStiffness) *
                         (usesHertzLaw ? detail::sqrt(5.0 / 6.0) : 1);
        rollingDamping = detail::computeContactDashpot(dissipation, effectiveMass, rollingStiffness);
        torsionalDamping = detail::computeContactDashpot(dissipation, effectiveMass, torsionalStiffness);
    }

    /// Resolves the current sphere-related stiffnesses and dashpots, starting from the prescribed pair values.
    /// @param[in,out] normalStiffness Normal spring stiffness [N/m].
    /// @param[in,out] slidingStiffness Sliding spring stiffness [N/m].
    /// @param[in,out] rollingStiffness Rolling spring stiffness [N/m].
    /// @param[in,out] torsionalStiffness Torsional spring stiffness [N/m].
    /// @param[in,out] normalDamping Normal dashpot coefficient [kg/s].
    /// @param[in,out] slidingDamping Sliding dashpot coefficient [kg/s].
    /// @param[in,out] rollingDamping Rolling dashpot coefficient [kg/s].
    /// @param[in,out] torsionalDamping Torsional dashpot coefficient [kg/s].
    FUNDEM_MATH_HD inline void computeSphereContactCoefficients(
        Real& normalStiffness,
        Real& slidingStiffness,
        Real& rollingStiffness,
        Real& torsionalStiffness,
        Real& normalDamping,
        Real& slidingDamping,
        Real& rollingDamping,
        Real& torsionalDamping,
        bool usesHertzLaw,
        bool prescribedDashpots,
        Real masterYoungModulus,
        Real masterPoissonRatio,
        Real slaveYoungModulus,
        Real slavePoissonRatio,
        Real effectiveRadius,
        Real overlap,
        Real effectiveMass,
        Real dissipation) noexcept
    {
        if (usesHertzLaw)
        {
            computeHertzMindlinStiffness(
                normalStiffness, slidingStiffness, rollingStiffness, torsionalStiffness,
                masterYoungModulus, masterPoissonRatio, slaveYoungModulus, slavePoissonRatio,
                effectiveRadius, overlap);
        }
        if (!prescribedDashpots)
        {
            computeSphereContactDamping(
                normalDamping, slidingDamping, rollingDamping, torsionalDamping,
                usesHertzLaw, dissipation, effectiveMass,
                normalStiffness, slidingStiffness, rollingStiffness, torsionalStiffness);
        }
    }

    /// Converts stiffnesses per unit area and pair dashpots into coefficients for one level-set surface node.
    /// @param[in,out] normalStiffness Normal stiffness per area on input [N/m³], nodal stiffness on return [N/m].
    /// @param[in,out] tangentialStiffness Tangential stiffness per area [N/m³], then nodal stiffness [N/m].
    /// @param[in,out] normalDamping Pair dashpot coefficient on input and nodal coefficient on return [kg/s].
    /// @param[in,out] tangentialDamping Pair dashpot coefficient on input and nodal coefficient on return [kg/s].
    FUNDEM_MATH_HD inline void computeLevelSetContactCoefficients(
        Real& normalStiffness,
        Real& tangentialStiffness,
        Real& normalDamping,
        Real& tangentialDamping,
        Real tributaryArea,
        Real nodalEffectiveMass,
        Real masterInverseMass,
        Real slaveInverseMass,
        bool prescribedDashpots,
        Real dissipation) noexcept
    {
        if (tributaryArea <= 0)
        {
            normalStiffness = tangentialStiffness = normalDamping = tangentialDamping = 0;
            return;
        }
        normalStiffness *= tributaryArea;
        tangentialStiffness *= tributaryArea;
        if (prescribedDashpots)
        {
            const Real areaFraction = nodalEffectiveMass * (masterInverseMass + slaveInverseMass);
            normalDamping *= areaFraction;
            tangentialDamping *= areaFraction;
        }
        else
        {
            normalDamping = detail::computeContactDashpot(dissipation, nodalEffectiveMass, normalStiffness);
            tangentialDamping = detail::computeContactDashpot(dissipation, nodalEffectiveMass, tangentialStiffness);
        }
    }

    /// Returns the recoverable compression energy [J] of a linear or Hertz normal spring.
    FUNDEM_MATH_HD inline Real computeNormalContactEnergy(
        Real overlap,
        Real normalStiffness,
        bool usesHertzLaw) noexcept
    {
        const Real elasticForce = normalStiffness * overlap;
        return overlap > 0 ? (usesHertzLaw ? 0.4 : 0.5) * elasticForce * overlap : 0;
    }

    /// Returns the energy [J] stored in a sliding, rolling or torsional spring.
    FUNDEM_MATH_HD inline Real computeSpringElasticEnergy(const Vec3& deformation, Real stiffness) noexcept
    {
        return dot(0.5 * deformation, stiffness * deformation);
    }

    /// Returns the normal and tangential contact force on the master [N] and advances the tangential spring.
    /// The normal points from slave to master. Friction uses the absolute value of the signed normal load.
    /// @param[in,out] tangentialSpring Tangential spring displacement carried between contact steps [m].
    /// @param[out] normalForceMagnitude Absolute normal contact force [N].
    FUNDEM_MATH_HD inline Vec3 updateContactForceAndSpring(
        Vec3& tangentialSpring,
        Real& normalForceMagnitude,
        const Vec3& normal,
        const Vec3& relativeVelocity,
        Real overlap,
        Real normalStiffness,
        Real tangentialStiffness,
        Real normalDamping,
        Real tangentialDamping,
        Real frictionCoefficient,
        Real timeStep) noexcept
    {
        if (overlap <= 0 || (normalStiffness == 0 && normalDamping == 0))
        {
            tangentialSpring = Vec3::zero();
            normalForceMagnitude = 0;
            return Vec3::zero();
        }

        const Real normalVelocity = dot(relativeVelocity, normal);
        const Real normalForce = normalStiffness * overlap - normalDamping * normalVelocity;
        normalForceMagnitude = detail::abs(normalForce);

        const Vec3 tangentialVelocity = relativeVelocity - normalVelocity * normal;
        tangentialSpring = detail::projectTangentSpring(tangentialSpring, normal);
        const Vec3 tangentialForce = detail::updateFrictionSpring(
            tangentialSpring, tangentialVelocity,
            tangentialStiffness, tangentialDamping,
            frictionCoefficient * normalForceMagnitude, timeStep);
        return normalForce * normal + tangentialForce;
    }

    /// Returns the direct rolling and torsional torque on the master [N·m] and advances both spring histories.
    /// @param[in,out] rollingSpring Rolling spring displacement scaled by the effective radius [m].
    /// @param[in,out] torsionalSpring Displacement along the current normal, scaled by the effective diameter [m].
    FUNDEM_MATH_HD inline Vec3 updateSphereContactTorqueAndSprings(
        Vec3& rollingSpring,
        Vec3& torsionalSpring,
        const Vec3& normal,
        const Vec3& relativeAngularVelocity,
        Real effectiveRadius,
        Real normalForceMagnitude,
        Real rollingStiffness,
        Real torsionalStiffness,
        Real rollingDamping,
        Real torsionalDamping,
        Real rollingFriction,
        Real torsionalFriction,
        Real timeStep) noexcept
    {
        if (normalForceMagnitude == 0)
        {
            rollingSpring = torsionalSpring = Vec3::zero();
            return Vec3::zero();
        }

        const Vec3 rollingVelocity = -effectiveRadius * cross(normal, relativeAngularVelocity);
        rollingSpring = detail::projectTangentSpring(rollingSpring, normal);
        const Vec3 rollingForce = detail::updateFrictionSpring(
            rollingSpring, rollingVelocity,
            rollingStiffness, rollingDamping,
            rollingFriction * normalForceMagnitude, timeStep);

        const Real effectiveDiameter = 2 * effectiveRadius;
        const Vec3 torsionalVelocity = effectiveDiameter * dot(relativeAngularVelocity, normal) * normal;
        torsionalSpring = dot(torsionalSpring, normal) * normal;
        const Vec3 torsionalForce = detail::updateFrictionSpring(
            torsionalSpring, torsionalVelocity,
            torsionalStiffness, torsionalDamping,
            torsionalFriction * normalForceMagnitude, timeStep);
        return effectiveRadius * cross(normal, rollingForce) + effectiveDiameter * torsionalForce;
    }

    /// Advances the tangential spring once and returns the contact force and its recoverable energies.
    /// @param[in,out] tangentialSpring Tangential spring displacement carried between contact steps [m].
    /// @param[out] normalForceMagnitude Absolute normal contact force [N].
    /// @param[out] normalElasticEnergy Energy in the normal spring [J].
    /// @param[out] tangentialElasticEnergy Energy in the tangential spring [J].
    FUNDEM_MATH_HD inline Vec3 updateContactForceAndEnergies(
        Vec3& tangentialSpring,
        Real& normalForceMagnitude,
        Real& normalElasticEnergy,
        Real& tangentialElasticEnergy,
        const Vec3& normal,
        const Vec3& relativeVelocity,
        Real overlap,
        Real normalStiffness,
        Real tangentialStiffness,
        Real normalDamping,
        Real tangentialDamping,
        Real frictionCoefficient,
        bool usesHertzLaw,
        Real timeStep) noexcept
    {
        const Vec3 force = updateContactForceAndSpring(
            tangentialSpring, normalForceMagnitude,
            normal, relativeVelocity, overlap,
            normalStiffness, tangentialStiffness,
            normalDamping, tangentialDamping,
            frictionCoefficient, timeStep);
        normalElasticEnergy = computeNormalContactEnergy(overlap, normalStiffness, usesHertzLaw);
        tangentialElasticEnergy = computeSpringElasticEnergy(tangentialSpring, tangentialStiffness);
        return force;
    }

    /// Advances the rotational springs once and returns the direct torque and the two recoverable energies.
    /// @param[in,out] rollingSpring Rolling spring displacement scaled by the effective radius [m].
    /// @param[in,out] torsionalSpring Displacement along the current normal, scaled by the effective diameter [m].
    /// @param[out] rollingElasticEnergy Energy in the rolling spring [J].
    /// @param[out] torsionalElasticEnergy Energy in the torsional spring [J].
    FUNDEM_MATH_HD inline Vec3 updateSphereContactTorqueAndEnergies(
        Vec3& rollingSpring,
        Vec3& torsionalSpring,
        Real& rollingElasticEnergy,
        Real& torsionalElasticEnergy,
        const Vec3& normal,
        const Vec3& relativeAngularVelocity,
        Real effectiveRadius,
        Real normalForceMagnitude,
        Real rollingStiffness,
        Real torsionalStiffness,
        Real rollingDamping,
        Real torsionalDamping,
        Real rollingFriction,
        Real torsionalFriction,
        Real timeStep) noexcept
    {
        const Vec3 torque = updateSphereContactTorqueAndSprings(
            rollingSpring, torsionalSpring,
            normal, relativeAngularVelocity, effectiveRadius, normalForceMagnitude,
            rollingStiffness, torsionalStiffness,
            rollingDamping, torsionalDamping,
            rollingFriction, torsionalFriction, timeStep);
        rollingElasticEnergy = computeSpringElasticEnergy(rollingSpring, rollingStiffness);
        torsionalElasticEnergy = computeSpringElasticEnergy(torsionalSpring, torsionalStiffness);
        return torque;
    }
} // namespace fundem
