/// @file Bond.cpp
#include "Bond.h"

#include "material/types/BondMaterial.h"
#include "math/Constants.h"
#include "math/Mat3.h"
#include "math/Quaternion.h"
#include "particle/types/RigidBody.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace fundem
{
    namespace
    {
        // Switch axes near the x direction to keep the first tangent well conditioned.
        constexpr Real k_tangentAxisSwitch = 0.9;

        /// Rejects endpoint indices that do not address rows in their corresponding storages.
        void validateParticleIndices(
            int masterParticleIndex,
            std::size_t masterParticleCount,
            int slaveParticleIndex,
            std::size_t slaveParticleCount)
        {
            if (masterParticleIndex < 0 || static_cast<std::size_t>(masterParticleIndex) >= masterParticleCount)
            {
                throw std::out_of_range("Bond master particle index is outside its particle storage.");
            }
            if (slaveParticleIndex < 0 || static_cast<std::size_t>(slaveParticleIndex) >= slaveParticleCount)
            {
                throw std::out_of_range("Bond slave particle index is outside its particle storage.");
            }
        }

        /// Rejects a reference midpoint with nonfinite coordinates.
        void validateReferenceMidpoint(const Vec3& referenceMidpoint)
        {
            if (!isFinite(referenceMidpoint))
            {
                throw std::invalid_argument("Bond reference midpoint must be finite.");
            }
        }

        /// Checks the position and unit orientation used to build a local anchor.
        void validateBondPose(const RigidBody& particle)
        {
            if (!isFinite(particle.position()) || !isNearlyEqual(norm(particle.orientation()), 1))
            {
                throw std::invalid_argument("Bond endpoints require finite particle positions and unit orientations.");
            }
        }

        /// Normalizes the world reference normal and rejects a degenerate direction.
        Vec3 normalizeReferenceNormal(Vec3 referenceNormal)
        {
            if (!tryNormalize(referenceNormal, 0))
            {
                throw std::invalid_argument("Bond reference normal must be finite and nonzero.");
            }
            return referenceNormal;
        }

        /// Returns the supplied energy after checking that it is finite and nonnegative [J].
        Real validateElasticEnergy(Real elasticEnergy)
        {
            if (!isFiniteNonnegative(elasticEnergy))
            {
                throw std::invalid_argument("Bond elastic energy must be finite and nonnegative.");
            }
            return elasticEnergy;
        }
    } // namespace

    void Bond::setParticlePair(
        const SphereStorage& spheres,
        const Vec3& referenceMidpoint,
        const Vec3& referenceNormal,
        int masterParticleIndex,
        int slaveParticleIndex)
    {
        validateParticleIndices(masterParticleIndex, spheres.size(), slaveParticleIndex, spheres.size());
        const auto& masterParticle = spheres.host(static_cast<std::size_t>(masterParticleIndex));
        const auto& slaveParticle = spheres.host(static_cast<std::size_t>(slaveParticleIndex));
        assignParticlePair(masterParticle, slaveParticle, referenceMidpoint, referenceNormal,
                           PairType::SphereSphere, masterParticleIndex, slaveParticleIndex);
    }

    void Bond::setParticlePair(
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& referenceMidpoint,
        const Vec3& referenceNormal,
        int masterParticleIndex,
        int slaveParticleIndex)
    {
        validateParticleIndices(masterParticleIndex, levelSetParticles.size(), slaveParticleIndex, levelSetParticles.size());
        const auto& masterParticle = levelSetParticles.host(static_cast<std::size_t>(masterParticleIndex));
        const auto& slaveParticle = levelSetParticles.host(static_cast<std::size_t>(slaveParticleIndex));
        assignParticlePair(masterParticle, slaveParticle, referenceMidpoint, referenceNormal,
                           PairType::LevelSetLevelSet, masterParticleIndex, slaveParticleIndex);
    }

    void Bond::setParticlePair(
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const Vec3& referenceMidpoint,
        const Vec3& referenceNormal,
        int masterParticleIndex,
        int slaveParticleIndex)
    {
        validateParticleIndices(masterParticleIndex, spheres.size(), slaveParticleIndex, levelSetParticles.size());
        const auto& masterParticle = spheres.host(static_cast<std::size_t>(masterParticleIndex));
        const auto& slaveParticle = levelSetParticles.host(static_cast<std::size_t>(slaveParticleIndex));
        assignParticlePair(masterParticle, slaveParticle, referenceMidpoint, referenceNormal,
                           PairType::SphereLevelSet, masterParticleIndex, slaveParticleIndex);
    }

    void Bond::assignParticlePair(
        const RigidBody& masterParticle,
        const RigidBody& slaveParticle,
        const Vec3& referenceMidpoint,
        const Vec3& referenceNormal,
        PairType pairType,
        int masterParticleIndex,
        int slaveParticleIndex)
    {
        if (pairType != PairType::SphereLevelSet && masterParticleIndex == slaveParticleIndex)
        {
            throw std::invalid_argument("A bond requires two distinct particles.");
        }
        validateReferenceMidpoint(referenceMidpoint);
        validateBondPose(masterParticle);
        validateBondPose(slaveParticle);
        const Vec3 slaveEndpointNormal = normalizeReferenceNormal(referenceNormal);
        const Vec3 masterEndpointNormal = -slaveEndpointNormal;
        const Vec3 tangentReferenceAxis = std::abs(masterEndpointNormal.x) < k_tangentAxisSwitch
            ? Vec3::unitX() : Vec3::unitY();
        const Vec3 firstTangent = normalizedOrZero(cross(tangentReferenceAxis, masterEndpointNormal));
        const Vec3 secondTangent = cross(masterEndpointNormal, firstTangent);
        const Mat3 worldToMaster = rotationMatrixUnit(conjugate(masterParticle.orientation()));
        const Mat3 worldToSlave = rotationMatrixUnit(conjugate(slaveParticle.orientation()));
        const Vec3 halfLengthOffset = (referenceLength_ / 2) * slaveEndpointNormal;

        const Vec3 masterLocalEndpointPosition = worldToMaster * ((referenceMidpoint - masterParticle.position()) + halfLengthOffset);
        const Vec3 slaveLocalEndpointPosition = worldToSlave * ((referenceMidpoint - slaveParticle.position()) - halfLengthOffset);

        referenceMidpoint_ = referenceMidpoint;
        referenceNormal_ = slaveEndpointNormal;
        point_ = referenceMidpoint;
        normal_ = slaveEndpointNormal;
        masterEndpointLocalPosition_ = masterLocalEndpointPosition;
        slaveEndpointLocalPosition_ = slaveLocalEndpointPosition;
        masterEndpointLocalNormal_ = worldToMaster * masterEndpointNormal;
        masterEndpointLocalTangent1_ = worldToMaster * firstTangent;
        masterEndpointLocalTangent2_ = worldToMaster * secondTangent;
        slaveEndpointLocalNormal_ = worldToSlave * slaveEndpointNormal;
        slaveEndpointLocalTangent1_ = worldToSlave * firstTangent;
        slaveEndpointLocalTangent2_ = worldToSlave * secondTangent;
        pairType_ = pairType;
        masterParticleIndex_ = masterParticleIndex;
        slaveParticleIndex_ = slaveParticleIndex;
        masterPrecedesSlave_ = pairType == PairType::SphereLevelSet || masterParticleIndex < slaveParticleIndex;
    }

    void Bond::setBondMaterialIndexAndCrossSectionArea(
        const BondMaterial& bondMaterial,
        int bondMaterialIndex,
        Real crossSectionArea)
    {
        if (bondMaterialIndex < 0)
        {
            throw std::invalid_argument("Bond material index must be nonnegative.");
        }
        if (!isFiniteNonnegative(crossSectionArea))
        {
            throw std::invalid_argument("Bond cross-sectional area must be finite and nonnegative.");
        }
        if (bondMaterial.isFractureEnabled())
        {
            if (!bondMaterial.isValid())
            {
                throw std::invalid_argument("Bond fracture requires a valid material with positive tensile strength and cohesion.");
            }
            if (crossSectionArea == 0)
            {
                throw std::invalid_argument("Bond fracture requires a positive cross-sectional area.");
            }
        }
        bondMaterialIndex_ = bondMaterialIndex;
        crossSectionArea_ = crossSectionArea;
    }

    void Bond::setReferenceMidpoint(const Vec3& referenceMidpoint)
    {
        validateReferenceMidpoint(referenceMidpoint);
        referenceMidpoint_ = referenceMidpoint;
    }

    void Bond::setReferenceNormal(const Vec3& referenceNormal)
    {
        referenceNormal_ = normalizeReferenceNormal(referenceNormal);
    }

    void Bond::setReferenceLength(Real referenceLength)
    {
        if (!isFiniteNonnegative(referenceLength))
        {
            throw std::invalid_argument("Bond reference length must be finite and nonnegative.");
        }
        if (pairType_ != PairType::Unassigned && referenceLength != referenceLength_)
        {
            const Real halfLengthChange = (referenceLength - referenceLength_) * 0.5;
            const Vec3 masterPosition = masterEndpointLocalPosition_ - halfLengthChange * masterEndpointLocalNormal_;
            const Vec3 slavePosition = slaveEndpointLocalPosition_ - halfLengthChange * slaveEndpointLocalNormal_;
            masterEndpointLocalPosition_ = masterPosition;
            slaveEndpointLocalPosition_ = slavePosition;
        }
        referenceLength_ = referenceLength;
    }

    void Bond::setStiffness(Real axialStiffness, Real shearStiffness, Real bendingStiffness, Real torsionalStiffness)
    {
        if (!isFiniteNonnegative(axialStiffness) || !isFiniteNonnegative(shearStiffness) ||
            !isFiniteNonnegative(bendingStiffness) || !isFiniteNonnegative(torsionalStiffness))
        {
            throw std::invalid_argument("Bond stiffnesses must be finite and nonnegative.");
        }
        axialStiffness_ = axialStiffness;
        shearStiffness_ = shearStiffness;
        bendingStiffness_ = bendingStiffness;
        torsionalStiffness_ = torsionalStiffness;
    }

    void Bond::setBeamStiffness(
        const BondMaterialStorage& bondMaterialStorage,
        Real crossSectionRadius,
        Real referenceLength)
    {
        if (bondMaterialIndex_ < 0 || static_cast<std::size_t>(bondMaterialIndex_) >= bondMaterialStorage.size())
        {
            return;
        }
        const auto& bondMaterial = bondMaterialStorage.host(static_cast<std::size_t>(bondMaterialIndex_));

        if (!isFinite(crossSectionRadius) || crossSectionRadius <= 0 || !isFinite(referenceLength) || referenceLength <= 0)
        {
            throw std::invalid_argument("Bond beam radius and reference length must be finite and positive.");
        }
        if (!isFinite(bondMaterial.youngModulus()) || bondMaterial.youngModulus() <= 0 ||
            !(bondMaterial.poissonRatio() > -1 && bondMaterial.poissonRatio() < 0.5))
        {
            throw std::invalid_argument("Bond beam requires positive finite Young's modulus and Poisson's ratio in (-1, 0.5).");
        }

        const Real radiusSquared = crossSectionRadius * crossSectionRadius;
        const Real area = k_pi * radiusSquared;
        const Real secondMomentOfArea = area * radiusSquared / 4;
        const Real youngModulus = bondMaterial.youngModulus();
        // The checked Poisson ratio is greater than -1, so the shear modulus denominator is positive.
        const Real shearModulus = youngModulus / (2 * (1 + bondMaterial.poissonRatio()));

        setBondMaterialIndexAndCrossSectionArea(bondMaterial, bondMaterialIndex_, area);
        setReferenceLength(referenceLength);
        // The beam dimensions above require a positive reference length for all four stiffnesses.
        axialStiffness_ = youngModulus * area / referenceLength;
        shearStiffness_ = 12 * youngModulus * secondMomentOfArea / (referenceLength * referenceLength * referenceLength);
        bendingStiffness_ = youngModulus * secondMomentOfArea / referenceLength;
        torsionalStiffness_ = shearModulus * (2 * secondMomentOfArea) / referenceLength;
    }

    void Bond::setForce(const Vec3& force)
    {
        if (!isFinite(force))
        {
            throw std::invalid_argument("Bond force must be finite.");
        }
        force_ = force;
    }

    void Bond::setSectionTorque(const Vec3& sectionTorque)
    {
        if (!isFinite(sectionTorque))
        {
            throw std::invalid_argument("Bond section torque must be finite.");
        }
        sectionTorque_ = sectionTorque;
    }

    void Bond::setAxialElasticEnergy(Real axialElasticEnergy)
    {
        axialElasticEnergy_ = validateElasticEnergy(axialElasticEnergy);
    }

    void Bond::setShearElasticEnergy(Real shearElasticEnergy)
    {
        shearElasticEnergy_ = validateElasticEnergy(shearElasticEnergy);
    }

    void Bond::setBendingElasticEnergy(Real bendingElasticEnergy)
    {
        bendingElasticEnergy_ = validateElasticEnergy(bendingElasticEnergy);
    }

    void Bond::setTorsionalElasticEnergy(Real torsionalElasticEnergy)
    {
        torsionalElasticEnergy_ = validateElasticEnergy(torsionalElasticEnergy);
    }
} // namespace fundem
