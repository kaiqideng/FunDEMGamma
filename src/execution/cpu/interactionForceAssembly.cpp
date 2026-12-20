/// @file interactionForceAssembly.cpp
#include "interactionForceAssembly.h"

#include "execution/sharedCore/bondFunction.h"
#include "execution/sharedCore/contactFunction.h"
#include "execution/sharedCore/periodicBoundary.h"
#include "math/Indexing.h"
#include "math/Quaternion.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <cstddef>

namespace fundem
{
    namespace
    {
        /// Resets world force and torque on every host row before interaction assembly.
        /// @tparam t_particleStorage Sphere or level-set table with writable host particle rows.
        /// @param[in,out] particles Table whose accumulated loads are cleared.
        template <class t_particleStorage>
        void launchClearParticleLoads(t_particleStorage& particles)
        {
            const std::size_t particleCount = particles.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(particleCount >= 1024)
#endif
            for (std::size_t particleIndex = 0; particleIndex < particleCount; ++particleIndex)
            {
                auto& particle = particles.host(particleIndex);
                particle.setForce({});
                particle.setTorque({});
            }
        }

#ifdef _OPENMP
        /// Adds each component atomically when different workers can contribute to the same particle.
        void addParticleLoadAtomically(RigidBody& particle, const Vec3& force, const Vec3& torque)
        {
            auto& accumulatedForce = particle.*PointMass::k_forceMember;
            auto& accumulatedTorque = particle.*RigidBody::k_torqueMember;
            for (std::size_t axis = 0; axis < Vec3::size(); ++axis)
            {
#pragma omp atomic update
                accumulatedForce[axis] += force[axis];
#pragma omp atomic update
                accumulatedTorque[axis] += torque[axis];
            }
        }
#endif

        /// Dispatches an interaction loop and selects its endpoint load accumulation once.
        /// @tparam t_combineMasterLoads Whether to accumulate consecutive loads for the same master per worker.
        /// @tparam t_assemble Callback that evaluates one row and passes its endpoint loads to the accumulator.
        /// @tparam t_index Index type of the input contact or bond rows.
        /// @param assembleRow Evaluates the row and provides the two endpoint loads.
        /// @param rowCount Number of active rows to evaluate.
        template <bool t_combineMasterLoads, class t_assemble, class t_index>
        void launchAssembleRows(const t_assemble& assembleRow, t_index rowCount)
        {
#ifdef _OPENMP
            constexpr t_index k_minimumParallelRowCount = 1024;
            if (rowCount >= k_minimumParallelRowCount && omp_get_max_threads() > 1)
            {
#pragma omp parallel
                {
                    RigidBody* currentMaster = nullptr;
                    Vec3 forceOnCurrentMaster{};
                    Vec3 torqueOnCurrentMaster{};
                    const auto accumulateLoads = [&](RigidBody& master, RigidBody& slave, const Vec3& forceOnMaster,
                                                     const Vec3& masterTorque, const Vec3& slaveTorque)
                    {
                        if constexpr (t_combineMasterLoads)
                        {
                            // Level-set node contacts are stored in master order.
                            if (currentMaster == &master)
                            {
                                forceOnCurrentMaster += forceOnMaster;
                                torqueOnCurrentMaster += masterTorque;
                            }
                            else
                            {
                                if (currentMaster != nullptr)
                                {
                                    // Another worker may also load this master, including as its slave.
                                    addParticleLoadAtomically(
                                        *currentMaster, forceOnCurrentMaster, torqueOnCurrentMaster);
                                }
                                currentMaster = &master;
                                forceOnCurrentMaster = forceOnMaster;
                                torqueOnCurrentMaster = masterTorque;
                            }
                        }
                        else
                        {
                            addParticleLoadAtomically(master, forceOnMaster, masterTorque);
                        }
                        addParticleLoadAtomically(slave, -forceOnMaster, slaveTorque);
                    };
#pragma omp for schedule(static) nowait
                    for (t_index rowIndex = 0; rowIndex < rowCount; ++rowIndex)
                    {
                        assembleRow(rowIndex, accumulateLoads);
                    }
                    if constexpr (t_combineMasterLoads)
                    {
                        if (currentMaster != nullptr)
                        {
                            addParticleLoadAtomically(*currentMaster, forceOnCurrentMaster, torqueOnCurrentMaster);
                        }
                    }
                }
                return;
            }
#endif
            const auto accumulateLoads = [](RigidBody& master, RigidBody& slave, const Vec3& forceOnMaster,
                                            const Vec3& masterTorque, const Vec3& slaveTorque)
            {
                master.addForce(forceOnMaster);
                master.addTorque(masterTorque);
                slave.addForce(-forceOnMaster);
                slave.addTorque(slaveTorque);
            };
            for (t_index rowIndex = 0; rowIndex < rowCount; ++rowIndex)
            {
                assembleRow(rowIndex, accumulateLoads);
            }
        }

        /// Accumulates equal and opposite contact forces and their torques at the two particle centers.
        /// @tparam t_accumulate Callback that adds both endpoint loads.
        /// @param[in,out] master Particle receiving the contact force and the given direct torque.
        /// @param[in,out] slave Particle receiving their opposites.
        /// @param slaveImagePosition Slave center expressed in the contact point's coordinates [m].
        /// @param directTorque Direct contact torque on the master, excluding the force lever arm [N·m].
        /// @param accumulateLoads Endpoint accumulator selected for the row loop.
        template <class t_accumulate>
        void assembleContactLoad(
            RigidBody& master,
            RigidBody& slave,
            const Contact& contact,
            const Vec3& slaveImagePosition,
            const Vec3& directTorque,
            const t_accumulate& accumulateLoads)
        {
            const Vec3& forceOnMaster = contact.force();
            const Vec3 masterTorque = computeTorqueAtParticleCenter(
                contact.point() - master.position(),
                forceOnMaster, directTorque);
            const Vec3 slaveTorque = computeTorqueAtParticleCenter(
                contact.point() - slaveImagePosition,
                -forceOnMaster, -directTorque);
            accumulateLoads(master, slave, forceOnMaster, masterTorque, slaveTorque);
        }

        /// Updates sphere-related spring histories and assembles the contact loads on both host particles.
        /// @tparam t_slaveStorage Sphere or level-set table indexed by the contact slave rows.
        /// @param[in,out] masters Sphere load accumulators.
        /// @param[in,out] slaves Slave load accumulators. May alias masters for a sphere pair.
        /// @param[in,out] interactions Active contact rows, updated in place.
        /// @param minimumBoundary Lower domain corner [m].
        /// @param domainLength Domain lengths [m].
        /// @param periodicAxes Periodic axes in x, y, z order.
        template <class t_slaveStorage>
        void launchAssembleSphereRelatedContacts(
            SphereStorage& masters,
            t_slaveStorage& slaves,
            SphereRelatedInteractionStorage& interactions,
            const ParticleMaterialStorage& particleMaterials,
            const LinearContactMaterialStorage& contactMaterials,
            const Vec3& minimumBoundary,
            const Vec3& domainLength,
            const FixedArray<bool, 3>& periodicAxes,
            Real timeStep)
        {
            const bool usesPeriodicBoundaries = periodicAxes[0] || periodicAxes[1] || periodicAxes[2];
            const int contactCount = interactions.contactCount();
            auto& contacts = interactions.contacts();
            launchAssembleRows<false>([&](int contactIndex, const auto& accumulateLoads)
            {
                auto& contact = contacts.host(contactIndex);
                auto& master = masters.host(contact.masterParticleIndex());
                auto& slave = slaves.host(contact.slaveParticleIndex());
                const int masterParticleMaterialIndex = master.particleMaterialIndex();
                const int slaveParticleMaterialIndex = slave.particleMaterialIndex();
                const auto contactMaterialIndex = unorderedPairIndex(
                    masterParticleMaterialIndex, slaveParticleMaterialIndex);
                const auto& contactMaterial = contactMaterials.host(contactMaterialIndex);
                const auto& masterParticleMaterial = particleMaterials.host(masterParticleMaterialIndex);
                const auto& slaveParticleMaterial = particleMaterials.host(slaveParticleMaterialIndex);
                const bool usesHertzLaw = !contactMaterial.isStiffnessEnabled();
                Real normalStiffness = contactMaterial.normalStiffness();
                Real slidingStiffness = contactMaterial.slidingStiffness();
                Real rollingStiffness = contactMaterial.rollingStiffness();
                Real torsionalStiffness = contactMaterial.torsionalStiffness();
                Real normalDamping = contactMaterial.normalDampingCoefficient();
                Real slidingDamping = contactMaterial.slidingDampingCoefficient();
                Real rollingDamping = contactMaterial.rollingDampingCoefficient();
                Real torsionalDamping = contactMaterial.torsionalDampingCoefficient();
                computeSphereContactCoefficients(
                    normalStiffness, slidingStiffness, rollingStiffness, torsionalStiffness,
                    normalDamping, slidingDamping, rollingDamping, torsionalDamping,
                    usesHertzLaw, contactMaterial.isDashpotDampingEnabled(),
                    masterParticleMaterial.youngModulus(), masterParticleMaterial.poissonRatio(),
                    slaveParticleMaterial.youngModulus(), slaveParticleMaterial.poissonRatio(),
                    contact.effectiveRadius(), contact.overlap(), contact.effectiveMass(),
                    contactMaterial.dissipationCoefficient());

                Vec3 slaveImagePosition = slave.position();
                if (usesPeriodicBoundaries)
                {
                    FixedArray<int, 3> slaveImageIndex;
                    slaveImagePosition = computePeriodicSlavePosition(
                        slaveImageIndex, master.position(), slave.position(),
                        minimumBoundary, domainLength, periodicAxes);
                }
                const Vec3 relativeContactVelocity = computeRelativeContactVelocity(
                    contact.point(),
                    master.position(), master.velocity(), master.angularVelocity(),
                    slaveImagePosition, slave.velocity(), slave.angularVelocity());
                const Vec3 forceOnMaster = updateContactForceAndEnergies(
                    contact.*SphereRelatedContact::k_slidingSpringDeformationMember,
                    contact.*Contact::k_normalForceMagnitudeMember,
                    contact.*Contact::k_normalElasticEnergyMember,
                    contact.*SphereRelatedContact::k_slidingElasticEnergyMember,
                    contact.normal(), relativeContactVelocity, contact.overlap(),
                    normalStiffness, slidingStiffness,
                    normalDamping, slidingDamping,
                    contactMaterial.slidingFrictionCoefficient(),
                    usesHertzLaw, timeStep);
                contact.setForce(forceOnMaster);
                const Vec3 directTorque = updateSphereContactTorqueAndEnergies(
                    contact.*SphereRelatedContact::k_rollingSpringDeformationMember,
                    contact.*SphereRelatedContact::k_torsionalSpringDeformationMember,
                    contact.*SphereRelatedContact::k_rollingElasticEnergyMember,
                    contact.*SphereRelatedContact::k_torsionalElasticEnergyMember,
                    contact.normal(), master.angularVelocity() - slave.angularVelocity(),
                    contact.effectiveRadius(), contact.normalForceMagnitude(),
                    rollingStiffness, torsionalStiffness,
                    rollingDamping, torsionalDamping,
                    contactMaterial.rollingFrictionCoefficient(), contactMaterial.torsionalFrictionCoefficient(),
                    timeStep);
                contact.setTorque(directTorque);
                assembleContactLoad(master, slave, contact, slaveImagePosition, contact.torque(), accumulateLoads);
            }, contactCount);
        }

        /// Evaluates host bond responses and damage and accumulates the surviving loads at both endpoints.
        /// @tparam t_masterStorage Host particle table indexed by the master endpoints.
        /// @tparam t_slaveStorage Host particle table indexed by the slave endpoints.
        /// @param[in,out] masters Master load accumulators.
        /// @param[in,out] slaves Slave load accumulators. May alias masters.
        /// @param[in,out] bonds Bond responses and persistent damage state, committed during the call.
        template <class t_masterStorage, class t_slaveStorage>
        void launchAssembleBondForces(
            t_masterStorage& masters,
            t_slaveStorage& slaves,
            BondStorage& bonds,
            const BondMaterialStorage& bondMaterials)
        {
            const std::size_t bondCount = bonds.size();
            launchAssembleRows<false>([&](std::size_t bondIndex, const auto& accumulateLoads)
            {
                auto& bond = bonds.host(bondIndex);
                Vec3& forceOnMaster = bond.*Bond::k_forceMember;
                Vec3& sectionTorque = bond.*Bond::k_sectionTorqueMember;
                Real& axialEnergy = bond.*Bond::k_axialElasticEnergyMember;
                Real& shearEnergy = bond.*Bond::k_shearElasticEnergyMember;
                Real& bendingEnergy = bond.*Bond::k_bendingElasticEnergyMember;
                Real& torsionalEnergy = bond.*Bond::k_torsionalElasticEnergyMember;
                Real& damageFactor = bond.*Bond::k_damageFactorMember;
                if (damageFactor >= 1)
                {
                    clearBondResponse(
                        forceOnMaster, sectionTorque,
                        axialEnergy, shearEnergy, bendingEnergy, torsionalEnergy);
                    return;
                }

                auto& master = masters.host(bond.masterParticleIndex());
                auto& slave = slaves.host(bond.slaveParticleIndex());
                const auto& bondMaterial = bondMaterials.host(bond.bondMaterialIndex());
                const Quaternion masterOrientation = master.orientation();
                const Quaternion slaveOrientation = slave.orientation();
                const Vec3& masterPosition = master.position();
                const Vec3& slavePosition = slave.position();
                const Vec3 centerSeparation = masterPosition - slavePosition;
                Vec3 masterArm, slaveArm;
                const Vec3 anchorSeparation = computeBondAnchorSeparation(
                    masterArm, slaveArm,
                    centerSeparation,
                    masterOrientation, bond.masterEndpointLocalPosition(),
                    slaveOrientation, bond.slaveEndpointLocalPosition());
                bond.*Bond::k_pointMember = 0.5 * ((masterPosition + masterArm) + (slavePosition + slaveArm));
                const Vec3 masterLocalNormal = bond.masterEndpointLocalNormal();
                const Vec3 masterLocalTangent1 = bond.masterEndpointLocalTangent1();
                const Vec3 masterLocalTangent2 = bond.masterEndpointLocalTangent2();
                const Vec3 slaveLocalNormal = bond.slaveEndpointLocalNormal();
                const Vec3 slaveLocalTangent1 = bond.slaveEndpointLocalTangent1();
                const Vec3 slaveLocalTangent2 = bond.slaveEndpointLocalTangent2();
                const Real referenceLength = bond.referenceLength();
                const Real axialStiffness = bond.axialStiffness();
                const Real shearStiffness = bond.shearStiffness();
                const Real bendingStiffness = bond.bendingStiffness();
                const Real torsionalStiffness = bond.torsionalStiffness();

                Vec3& bondAxis = bond.*Bond::k_normalMember;
                Vec3 masterEndpointTorque, slaveEndpointTorque;
                Real axialDisplacement;
                computeBondForceAndTorques(
                    forceOnMaster, sectionTorque, masterEndpointTorque, slaveEndpointTorque,
                    bondAxis, axialDisplacement,
                    axialEnergy, shearEnergy, bendingEnergy, torsionalEnergy,
                    anchorSeparation, centerSeparation,
                    rotateUnit(masterOrientation, masterLocalNormal),
                    rotateUnit(masterOrientation, masterLocalTangent1),
                    rotateUnit(masterOrientation, masterLocalTangent2),
                    rotateUnit(slaveOrientation, slaveLocalNormal),
                    rotateUnit(slaveOrientation, slaveLocalTangent1),
                    rotateUnit(slaveOrientation, slaveLocalTangent2),
                    referenceLength,
                    axialStiffness, shearStiffness, bendingStiffness, torsionalStiffness,
                    bond.isMasterFirstInPairOrder());

                if (bondMaterial.isFractureEnabled())
                {
                    updateBondDamage(
                        damageFactor, bond.*Bond::k_damageStartedMember,
                        bond.*Bond::k_onsetEffectiveStressMember,
                        bond.*Bond::k_onsetEffectiveDisplacementMember,
                        bond.*Bond::k_maximumEffectiveDisplacementMember,
                        bond.*Bond::k_failureEffectiveDisplacementMember,
                        bond.*Bond::k_mixedModeCriticalEnergyReleaseRateMember,
                        forceOnMaster, sectionTorque, bondAxis,
                        axialEnergy, shearEnergy, bendingEnergy, torsionalEnergy,
                        bond.crossSectionArea(),
                        bondMaterial.isStiffnessSofteningEnabled(),
                        bondMaterial.tensileStrength(), bondMaterial.cohesion(),
                        bondMaterial.internalFrictionCoefficient(),
                        bondMaterial.modeICriticalEnergy(), bondMaterial.modeIICriticalEnergy(),
                        bondMaterial.modeMixityExponent());
                }
                applyBondDamageToResponse(
                    forceOnMaster, sectionTorque, masterEndpointTorque, slaveEndpointTorque,
                    axialEnergy, shearEnergy, bendingEnergy, torsionalEnergy,
                    bondAxis, axialDisplacement,
                    axialStiffness, damageFactor);
                if (damageFactor >= 1)
                {
                    return;
                }
                const Vec3 masterTorque = computeTorqueAtParticleCenter(masterArm, forceOnMaster, masterEndpointTorque);
                const Vec3 slaveTorque = computeTorqueAtParticleCenter(slaveArm, -forceOnMaster, slaveEndpointTorque);
                accumulateLoads(master, slave, forceOnMaster, masterTorque, slaveTorque);
            }, bondCount);
        }
    } // namespace

    void launchClearParticleLoads(SphereStorage& spheres)
    {
        launchClearParticleLoads<SphereStorage>(spheres);
    }

    void launchClearParticleLoads(LevelSetParticleStorage& levelSetParticles)
    {
        launchClearParticleLoads<LevelSetParticleStorage>(levelSetParticles);
    }

    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        Real timeStep)
    {
        launchAssembleInteractionForces(
            spheres, interactions, particleMaterials, contactMaterials, bondMaterials,
            {}, {}, {}, timeStep);
    }

    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real timeStep)
    {
        launchAssembleSphereRelatedContacts(
            spheres, spheres,
            interactions,
            particleMaterials, contactMaterials,
            minimumBoundary, domainLength, periodicAxes, timeStep);
        launchAssembleBondForces(spheres, spheres, interactions.bonds(), bondMaterials);
    }

    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        LevelSetParticleStorage& levelSetParticles,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        Real timeStep)
    {
        launchAssembleInteractionForces(
            spheres, levelSetParticles, interactions, particleMaterials, contactMaterials, bondMaterials,
            {}, {}, {}, timeStep);
    }

    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        LevelSetParticleStorage& levelSetParticles,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real timeStep)
    {
        launchAssembleSphereRelatedContacts(
            spheres, levelSetParticles,
            interactions,
            particleMaterials, contactMaterials,
            minimumBoundary, domainLength, periodicAxes, timeStep);
        launchAssembleBondForces(spheres, levelSetParticles, interactions.bonds(), bondMaterials);
    }

    void launchAssembleInteractionForces(
        LevelSetParticleStorage& levelSetParticles,
        LevelSetInteractionStorage& interactions,
        const LevelSetContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        Real timeStep)
    {
        launchAssembleInteractionForces(
            levelSetParticles, interactions, contactMaterials, bondMaterials,
            {}, {}, {}, timeStep);
    }

    void launchAssembleInteractionForces(
        LevelSetParticleStorage& levelSetParticles,
        LevelSetInteractionStorage& interactions,
        const LevelSetContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real timeStep)
    {
        const bool usesPeriodicBoundaries = periodicAxes[0] || periodicAxes[1] || periodicAxes[2];
        const int contactCount = interactions.contactCount();
        auto& contacts = interactions.contacts();
        launchAssembleRows<true>([&](int contactIndex, const auto& accumulateLoads)
        {
            auto& contact = contacts.host(contactIndex);
            auto& master = levelSetParticles.host(contact.masterParticleIndex());
            auto& slave = levelSetParticles.host(contact.slaveParticleIndex());
            const auto contactMaterialIndex = unorderedPairIndex(
                master.particleMaterialIndex(), slave.particleMaterialIndex());
            const auto& contactMaterial = contactMaterials.host(contactMaterialIndex);
            Real normalStiffness = contactMaterial.normalStiffnessPerUnitArea();
            Real tangentialStiffness = contactMaterial.tangentialStiffnessPerUnitArea();
            Real normalDamping = contactMaterial.normalDampingCoefficient();
            Real tangentialDamping = contactMaterial.tangentialDampingCoefficient();
            computeLevelSetContactCoefficients(
                normalStiffness, tangentialStiffness,
                normalDamping, tangentialDamping,
                contact.area(), contact.effectiveMass(),
                master.inverseMass(), slave.inverseMass(),
                contactMaterial.isDashpotDampingEnabled(), contactMaterial.dissipationCoefficient());

            Vec3 slaveImagePosition = slave.position();
            if (usesPeriodicBoundaries)
            {
                FixedArray<int, 3> slaveImageIndex;
                slaveImagePosition = computePeriodicSlavePosition(
                    slaveImageIndex, master.position(), slave.position(), minimumBoundary, domainLength, periodicAxes);
            }
            const Vec3 relativeContactVelocity = computeRelativeContactVelocity(
                contact.point(),
                master.position(), master.velocity(), master.angularVelocity(),
                slaveImagePosition, slave.velocity(), slave.angularVelocity());
            const Vec3 forceOnMaster = updateContactForceAndEnergies(
                contact.*LevelSetContact::k_tangentialSpringDeformationMember,
                contact.*Contact::k_normalForceMagnitudeMember,
                contact.*Contact::k_normalElasticEnergyMember,
                contact.*LevelSetContact::k_tangentialElasticEnergyMember,
                contact.normal(), relativeContactVelocity, contact.overlap(),
                normalStiffness, tangentialStiffness,
                normalDamping, tangentialDamping,
                contactMaterial.tangentialFrictionCoefficient(),
                false, timeStep);
            contact.setForce(forceOnMaster);
            assembleContactLoad(master, slave, contact, slaveImagePosition, Vec3::zero(), accumulateLoads);
        }, contactCount);
        launchAssembleBondForces(levelSetParticles, levelSetParticles, interactions.bonds(), bondMaterials);
    }
} // namespace fundem
