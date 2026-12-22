/// @file interactionForceAssemblyKernel.cu
#include "interactionForceAssemblyKernel.h"

#include "execution/sharedCore/bondFunction.h"
#include "execution/sharedCore/contactFunction.h"
#include "execution/sharedCore/periodicBoundary.h"
#include "math/Indexing.h"
#include "math/Quaternion.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace fundem
{
    namespace
    {
        constexpr unsigned k_threadsPerBlock = 128;

        /// Returns the number of CUDA blocks required for a nonempty particle or interaction table.
        unsigned computeBlockCount(std::size_t rowCount)
        {
            return static_cast<unsigned>(1 + (rowCount - 1) / k_threadsPerBlock);
        }

        /// Atomically adds the components of a world force and torque to one particle.
        /// @param[in,out] force Particle force accumulator [N].
        /// @param[in,out] torque Particle torque accumulator about its center [N·m].
        __device__ void addParticleLoad(
            Vec3& force,
            Vec3& torque,
            const Vec3& appliedForce,
            const Vec3& appliedTorque)
        {
            atomicAdd(&force.x, appliedForce.x);
            atomicAdd(&force.y, appliedForce.y);
            atomicAdd(&force.z, appliedForce.z);
            atomicAdd(&torque.x, appliedTorque.x);
            atomicAdd(&torque.y, appliedTorque.y);
            atomicAdd(&torque.z, appliedTorque.z);
        }

        /// Clears force and torque for each particle covered by the supplied device arrays.
        __global__ void clearParticleLoadsKernel(Vec3* forces, Vec3* torques, std::size_t particleCount)
        {
            const std::size_t particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
            if (particleIndex < particleCount)
            {
                forces[particleIndex] = Vec3::zero();
                torques[particleIndex] = Vec3::zero();
            }
        }

        /// Enqueues clearing of both load arrays when the device particle table has rows.
        /// @tparam t_particles Uploaded sphere or level-set storage with writable force and torque columns.
        /// @param[in,out] particles Table whose device load fields are reset.
        /// @param stream Stream receiving the clear kernel.
        template <class t_particles>
        void launchClearParticleLoads(t_particles& particles, cudaStream_t stream)
        {
            if (particles.canGrowTo(0))
            {
                return;
            }
            const auto forces = particles.template device<PointMass::ForceField>();
            if (forces.size_ > 0)
            {
                const auto torques = particles.template device<RigidBody::TorqueField>();
                clearParticleLoadsKernel<<<computeBlockCount(forces.size_), k_threadsPerBlock, 0, stream>>>(
                    forces.data_, torques.data_, forces.size_);
            }
        }

        using SphereRelatedContactRow = SphereRelatedContactStorage::FieldRow<SphereRelatedContactStorage::DeviceView>;
        using LevelSetContactRow = LevelSetContactStorage::FieldRow<LevelSetContactStorage::DeviceView>;

        /// Updates a sphere-related contact spring state using the pair coefficients and relative velocities.
        /// @param[out] directTorque Direct torque on the master, excluding the force lever arm [N·m].
        /// @param contact Writable row whose spring state and energies are advanced.
        /// @return Contact force on the master in world coordinates [N].
        __device__ Vec3 updateSphereRelatedContact(
            Vec3& directTorque,
            const SphereRelatedContactRow& contact,
            const LinearContactMaterialStorage::ConstDeviceView& contactMaterials,
            const ParticleMaterialStorage::ConstDeviceView& particleMaterials,
            const Vec3& relativeContactVelocity,
            const Vec3& relativeAngularVelocity,
            int masterParticleMaterialIndex,
            int slaveParticleMaterialIndex,
            Real timeStep)
        {
            using ContactMaterial = LinearContactMaterial;
            const auto contactMaterialIndex = unorderedPairIndex(
                masterParticleMaterialIndex, slaveParticleMaterialIndex);
            const auto contactMaterial = contactMaterials.row(contactMaterialIndex);
            const auto masterParticleMaterial = particleMaterials.row(masterParticleMaterialIndex);
            const auto slaveParticleMaterial = particleMaterials.row(slaveParticleMaterialIndex);
            const Vec3 normal = contact.get<Contact::NormalField>();
            const Real overlap = contact.get<Contact::OverlapField>();
            const Real effectiveRadius = contact.get<SphereRelatedContact::EffectiveRadiusField>();
            const bool usesHertzLaw = !contactMaterial.get<ContactMaterial::StiffnessEnabledField>();
            Real normalStiffness = contactMaterial.get<ContactMaterial::NormalStiffnessField>();
            Real slidingStiffness = contactMaterial.get<ContactMaterial::SlidingStiffnessField>();
            Real rollingStiffness = contactMaterial.get<ContactMaterial::RollingStiffnessField>();
            Real torsionalStiffness = contactMaterial.get<ContactMaterial::TorsionalStiffnessField>();
            Real normalDamping = contactMaterial.get<ContactMaterial::NormalDampingCoefficientField>();
            Real slidingDamping = contactMaterial.get<ContactMaterial::SlidingDampingCoefficientField>();
            Real rollingDamping = contactMaterial.get<ContactMaterial::RollingDampingCoefficientField>();
            Real torsionalDamping = contactMaterial.get<ContactMaterial::TorsionalDampingCoefficientField>();
            computeSphereContactCoefficients(
                normalStiffness, slidingStiffness, rollingStiffness, torsionalStiffness,
                normalDamping, slidingDamping, rollingDamping, torsionalDamping,
                usesHertzLaw, contactMaterial.get<ContactMaterial::DashpotDampingEnabledField>(),
                masterParticleMaterial.get<ParticleMaterial::YoungModulusField>(),
                masterParticleMaterial.get<ParticleMaterial::PoissonRatioField>(),
                slaveParticleMaterial.get<ParticleMaterial::YoungModulusField>(),
                slaveParticleMaterial.get<ParticleMaterial::PoissonRatioField>(),
                effectiveRadius, overlap, contact.get<Contact::EffectiveMassField>(),
                contactMaterial.get<ContactMaterial::DissipationCoefficientField>());
            const Vec3 forceOnMaster = updateContactForceAndEnergies(
                contact.get<SphereRelatedContact::SlidingSpringDeformationField>(),
                contact.get<Contact::NormalForceMagnitudeField>(),
                contact.get<Contact::NormalElasticEnergyField>(),
                contact.get<SphereRelatedContact::SlidingElasticEnergyField>(),
                normal, relativeContactVelocity, overlap,
                normalStiffness, slidingStiffness,
                normalDamping, slidingDamping,
                contactMaterial.get<ContactMaterial::SlidingFrictionCoefficientField>(),
                usesHertzLaw, timeStep);
            directTorque = updateSphereContactTorqueAndEnergies(
                contact.get<SphereRelatedContact::RollingSpringDeformationField>(),
                contact.get<SphereRelatedContact::TorsionalSpringDeformationField>(),
                contact.get<SphereRelatedContact::RollingElasticEnergyField>(),
                contact.get<SphereRelatedContact::TorsionalElasticEnergyField>(),
                normal, relativeAngularVelocity,
                effectiveRadius, contact.get<Contact::NormalForceMagnitudeField>(),
                rollingStiffness, torsionalStiffness,
                rollingDamping, torsionalDamping,
                contactMaterial.get<ContactMaterial::RollingFrictionCoefficientField>(),
                contactMaterial.get<ContactMaterial::TorsionalFrictionCoefficientField>(),
                timeStep);
            contact.get<SphereRelatedContact::TorqueField>() = directTorque;
            return forceOnMaster;
        }

        /// Updates one level-set node contact using its nodal stiffness and damping.
        /// @param contact Writable row whose tangential spring and energies are advanced.
        /// @return Contact force on the master in world coordinates [N].
        __device__ Vec3 updateLevelSetContact(
            const LevelSetContactRow& contact,
            const LevelSetContactMaterialStorage::ConstDeviceView& contactMaterials,
            const Vec3& relativeContactVelocity,
            int masterParticleMaterialIndex,
            int slaveParticleMaterialIndex,
            Real masterInverseMass,
            Real slaveInverseMass,
            Real timeStep)
        {
            using ContactMaterial = LevelSetContactMaterial;
            const auto contactMaterialIndex = unorderedPairIndex(
                masterParticleMaterialIndex, slaveParticleMaterialIndex);
            const auto contactMaterial = contactMaterials.row(contactMaterialIndex);
            Real normalStiffness = contactMaterial.get<ContactMaterial::NormalStiffnessPerUnitAreaField>();
            Real tangentialStiffness = contactMaterial.get<ContactMaterial::TangentialStiffnessPerUnitAreaField>();
            Real normalDamping = contactMaterial.get<ContactMaterial::NormalDampingCoefficientField>();
            Real tangentialDamping = contactMaterial.get<ContactMaterial::TangentialDampingCoefficientField>();
            computeLevelSetContactCoefficients(
                normalStiffness, tangentialStiffness,
                normalDamping, tangentialDamping,
                contact.get<LevelSetContact::AreaField>(), contact.get<Contact::EffectiveMassField>(),
                masterInverseMass, slaveInverseMass,
                contactMaterial.get<ContactMaterial::DashpotDampingEnabledField>(),
                contactMaterial.get<ContactMaterial::DissipationCoefficientField>());
            return updateContactForceAndEnergies(
                contact.get<LevelSetContact::TangentialSpringDeformationField>(),
                contact.get<Contact::NormalForceMagnitudeField>(),
                contact.get<Contact::NormalElasticEnergyField>(),
                contact.get<LevelSetContact::TangentialElasticEnergyField>(),
                contact.get<Contact::NormalField>(), relativeContactVelocity, contact.get<Contact::OverlapField>(),
                normalStiffness, tangentialStiffness,
                normalDamping, tangentialDamping,
                contactMaterial.get<ContactMaterial::TangentialFrictionCoefficientField>(),
                false, timeStep);
        }

        /// Traverses the scanned contact prefix and accumulates loads at both endpoints of each active row.
        /// @tparam t_masterView Writable sphere or level-set view used for master particle rows.
        /// @tparam t_slaveView Writable sphere or level-set view used for slave particle rows.
        /// @tparam t_contactView Writable sphere-related or level-set node contact view.
        /// @tparam t_contactMaterialView Read-only pair-material view matching the contact layout.
        /// @param minimumBoundary Lower domain corner [m].
        /// @param domainLength Domain lengths [m].
        /// @param periodicAxes Periodic axes in x, y, z order.
        template <class t_masterView, class t_slaveView, class t_contactView, class t_contactMaterialView>
        __global__ void assembleContactForcesKernel(
            t_masterView masters,
            t_slaveView slaves,
            t_contactView contacts,
            t_contactMaterialView contactMaterials,
            ParticleMaterialStorage::ConstDeviceView particleMaterials,
            Vec3 minimumBoundary,
            Vec3 domainLength,
            cuda::std::array<bool, 3> periodicAxes,
            const int* finalContactEndOffset,
            Real timeStep)
        {
            const int activeContactCount = *finalContactEndOffset;
            const std::ptrdiff_t stride = gridDim.x * blockDim.x;
            for (std::ptrdiff_t contactRow = static_cast<std::ptrdiff_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 contactRow < activeContactCount; contactRow += stride)
            {
                const auto contact = contacts.row(contactRow);
                const auto master = masters.row(contact.template get<Contact::MasterParticleIndexField>());
                const auto slave = slaves.row(contact.template get<Contact::SlaveParticleIndexField>());
                using Master = std::conditional_t<
                    std::is_same_v<t_masterView, SphereStorage::DeviceView>, Sphere, LevelSetParticle>;
                using Slave = std::conditional_t<
                    std::is_same_v<t_slaveView, SphereStorage::DeviceView>, Sphere, LevelSetParticle>;
                const int masterParticleMaterialIndex = master.template get<typename Master::ParticleMaterialIndexField>();
                const int slaveParticleMaterialIndex = slave.template get<typename Slave::ParticleMaterialIndexField>();
                const Vec3 contactPoint = contact.template get<Contact::PointField>();
                const Vec3 masterPosition = master.template get<PointMass::PositionField>();
                const Vec3 slaveImagePosition = computePeriodicSlavePosition(
                    masterPosition, slave.template get<PointMass::PositionField>(),
                    minimumBoundary, domainLength, periodicAxes);
                const Vec3 masterAngularVelocity = master.template get<RigidBody::AngularVelocityField>();
                const Vec3 slaveAngularVelocity = slave.template get<RigidBody::AngularVelocityField>();
                const Vec3 relativeContactVelocity = computeRelativeContactVelocity(
                    contactPoint,
                    masterPosition, master.template get<PointMass::VelocityField>(), masterAngularVelocity,
                    slaveImagePosition, slave.template get<PointMass::VelocityField>(), slaveAngularVelocity);
                Vec3 forceOnMaster, directTorque{};
                if constexpr (std::is_same_v<t_contactView, SphereRelatedContactStorage::DeviceView>)
                {
                    forceOnMaster = updateSphereRelatedContact(
                        directTorque, contact,
                        contactMaterials, particleMaterials,
                        relativeContactVelocity, masterAngularVelocity - slaveAngularVelocity,
                        masterParticleMaterialIndex, slaveParticleMaterialIndex,
                        timeStep);
                }
                else
                {
                    forceOnMaster = updateLevelSetContact(
                        contact, contactMaterials,
                        relativeContactVelocity,
                        masterParticleMaterialIndex, slaveParticleMaterialIndex,
                        master.template get<PointMass::InverseMassField>(),
                        slave.template get<PointMass::InverseMassField>(),
                        timeStep);
                }
                contact.template get<Contact::ForceField>() = forceOnMaster;
                const Vec3 masterTorque = computeTorqueAtParticleCenter(
                    contactPoint - masterPosition,
                    forceOnMaster, directTorque);
                const Vec3 slaveTorque = computeTorqueAtParticleCenter(
                    contactPoint - slaveImagePosition,
                    -forceOnMaster, -directTorque);
                addParticleLoad(
                    master.template get<PointMass::ForceField>(), master.template get<RigidBody::TorqueField>(),
                    forceOnMaster, masterTorque);
                addParticleLoad(
                    slave.template get<PointMass::ForceField>(), slave.template get<RigidBody::TorqueField>(),
                    -forceOnMaster, slaveTorque);
            }
        }

        /// Evaluates one bond per thread and commits its response, damage and endpoint loads.
        /// @tparam t_masterView Writable view matching the master particle table.
        /// @tparam t_slaveView Writable view matching the slave particle table.
        template <class t_masterView, class t_slaveView>
        __global__ void assembleBondForcesKernel(
            t_masterView masters,
            t_slaveView slaves,
            BondStorage::DeviceView bonds,
            BondMaterialStorage::ConstDeviceView bondMaterials)
        {
            const std::size_t bondIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (bondIndex >= bonds.size_)
            {
                return;
            }
            const auto bond = bonds.row(bondIndex);
            Vec3& forceOnMaster = bond.get<Bond::ForceField>();
            Vec3& sectionTorque = bond.get<Bond::SectionTorqueField>();
            Real& axialEnergy = bond.get<Bond::AxialElasticEnergyField>();
            Real& shearEnergy = bond.get<Bond::ShearElasticEnergyField>();
            Real& bendingEnergy = bond.get<Bond::BendingElasticEnergyField>();
            Real& torsionalEnergy = bond.get<Bond::TorsionalElasticEnergyField>();
            Real& damageFactor = bond.get<Bond::DamageFactorField>();
            if (damageFactor >= 1)
            {
                clearBondResponse(
                    forceOnMaster, sectionTorque,
                    axialEnergy, shearEnergy, bendingEnergy, torsionalEnergy);
                return;
            }

            const auto master = masters.row(bond.get<Bond::MasterParticleIndexField>());
            const auto slave = slaves.row(bond.get<Bond::SlaveParticleIndexField>());
            const auto bondMaterial = bondMaterials.row(bond.get<Bond::BondMaterialIndexField>());
            const Quaternion masterOrientation = master.template get<RigidBody::OrientationField>();
            const Quaternion slaveOrientation = slave.template get<RigidBody::OrientationField>();
            const Vec3 masterPosition = master.template get<PointMass::PositionField>();
            const Vec3 slavePosition = slave.template get<PointMass::PositionField>();
            const Vec3 centerSeparation = masterPosition - slavePosition;
            Vec3 masterArm, slaveArm;
            const Vec3 anchorSeparation = computeBondAnchorSeparation(
                masterArm, slaveArm,
                centerSeparation,
                masterOrientation, bond.get<Bond::MasterEndpointLocalPositionField>(),
                slaveOrientation, bond.get<Bond::SlaveEndpointLocalPositionField>());
            bond.get<Bond::PointField>() = 0.5 * ((masterPosition + masterArm) + (slavePosition + slaveArm));
            const Vec3 masterLocalNormal = bond.get<Bond::MasterEndpointLocalNormalField>();
            const Vec3 masterLocalTangent1 = bond.get<Bond::MasterEndpointLocalTangent1Field>();
            const Vec3 masterLocalTangent2 = bond.get<Bond::MasterEndpointLocalTangent2Field>();
            const Vec3 slaveLocalNormal = bond.get<Bond::SlaveEndpointLocalNormalField>();
            const Vec3 slaveLocalTangent1 = bond.get<Bond::SlaveEndpointLocalTangent1Field>();
            const Vec3 slaveLocalTangent2 = bond.get<Bond::SlaveEndpointLocalTangent2Field>();
            const Real referenceLength = bond.get<Bond::ReferenceLengthField>();
            const Real axialStiffness = bond.get<Bond::AxialStiffnessField>();
            const Real shearStiffness = bond.get<Bond::ShearStiffnessField>();
            const Real bendingStiffness = bond.get<Bond::BendingStiffnessField>();
            const Real torsionalStiffness = bond.get<Bond::TorsionalStiffnessField>();

            Vec3& bondAxis = bond.get<Bond::NormalField>();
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
                bond.get<Bond::MasterPrecedesSlaveField>());

            const auto fractureMode = bondMaterial.template get<BondMaterial::FractureModeField>();
            if (fractureMode != BondMaterial::FractureMode::Disabled)
            {
                updateBondDamage(
                    damageFactor, bond.get<Bond::DamageStartedField>(),
                    bond.get<Bond::OnsetEffectiveStressField>(),
                    bond.get<Bond::OnsetEffectiveDisplacementField>(),
                    bond.get<Bond::MaximumEffectiveDisplacementField>(),
                    bond.get<Bond::FailureEffectiveDisplacementField>(),
                    bond.get<Bond::MixedModeCriticalEnergyReleaseRateField>(),
                    forceOnMaster, sectionTorque, bondAxis,
                    axialEnergy, shearEnergy, bendingEnergy, torsionalEnergy,
                    bond.get<Bond::CrossSectionAreaField>(),
                    fractureMode == BondMaterial::FractureMode::StiffnessSoftening,
                    bondMaterial.template get<BondMaterial::TensileStrengthField>(),
                    bondMaterial.template get<BondMaterial::CohesionField>(),
                    bondMaterial.template get<BondMaterial::InternalFrictionCoefficientField>(),
                    bondMaterial.template get<BondMaterial::ModeICriticalEnergyField>(),
                    bondMaterial.template get<BondMaterial::ModeIICriticalEnergyField>(),
                    bondMaterial.template get<BondMaterial::ModeMixityExponentField>());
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
            addParticleLoad(
                master.template get<PointMass::ForceField>(), master.template get<RigidBody::TorqueField>(),
                forceOnMaster, masterTorque);
            addParticleLoad(
                slave.template get<PointMass::ForceField>(), slave.template get<RigidBody::TorqueField>(),
                -forceOnMaster, slaveTorque);
        }

        /// Enqueues the active contact response followed by the bond response on one stream.
        /// @tparam t_masterStorage Particle storage addressed by master endpoint indices.
        /// @tparam t_slaveStorage Particle storage addressed by slave endpoint indices.
        /// @tparam t_contactStorage Current contact table addressed by the active row range.
        /// @tparam t_contactMaterialStorage Pair-material storage for the selected contact model.
        /// @param[in,out] masters Master device load accumulators.
        /// @param[in,out] slaves Slave device load accumulators. May alias masters.
        /// @param[in,out] contacts Current contact rows, including response and spring state.
        /// @param[in,out] bonds Bond rows, including response and damage.
        /// @param contactRanges Device ranges describing the active prefix, independent of the contact capacity.
        /// @param minimumBoundary Lower domain corner [m].
        /// @param domainLength Domain lengths [m].
        /// @param periodicAxes Periodic axes in x, y, z order.
        /// @param stream Stream receiving both kernels.
        template <class t_masterStorage, class t_slaveStorage, class t_contactStorage, class t_contactMaterialStorage>
        void launchAssembleContactAndBondLoads(
            t_masterStorage& masters,
            t_slaveStorage& slaves,
            t_contactStorage& contacts,
            BondStorage& bonds,
            const NeighborRangeStorage& contactRanges,
            const t_contactMaterialStorage& contactMaterials,
            const BondMaterialStorage& bondMaterials,
            const Vec3& minimumBoundary,
            const Vec3& domainLength,
            const cuda::std::array<bool, 3>& periodicAxes,
            const ParticleMaterialStorage* particleMaterialStorage,
            Real timeStep,
            cudaStream_t stream)
        {
            // Bond-only batches may have reserved contact rows but no contact material table.
            if (contacts.deviceRowCount() && contactRanges.deviceRowCount() && contactMaterials.deviceRowCount())
            {
                const auto endOffsets = contactRanges.device<NeighborRange::EndOffsetField>();
                const auto contactView = contacts.device();
                const auto particleMaterialView = particleMaterialStorage
                    ? particleMaterialStorage->readOnlyDevice() : ParticleMaterialStorage::ConstDeviceView{{}};

                // Reuse a bounded grid even if an earlier dense step left many unused contact rows.
                constexpr unsigned k_maximumContactBlocks = 1024;
                const auto blockCount = std::min(k_maximumContactBlocks, computeBlockCount(contactView.size_));
                assembleContactForcesKernel<<<blockCount, k_threadsPerBlock, 0, stream>>>(
                    masters.device(), slaves.device(), contactView, contactMaterials.readOnlyDevice(), particleMaterialView,
                    minimumBoundary, domainLength, periodicAxes, endOffsets.data_ + endOffsets.size_ - 1, timeStep);
            }
            if (bonds.deviceRowCount() > 0)
            {
                const auto bondView = bonds.device();
                assembleBondForcesKernel<<<computeBlockCount(bondView.size_), k_threadsPerBlock, 0, stream>>>(
                    masters.device(), slaves.device(), bondView, bondMaterials.readOnlyDevice());
            }
        }
    } // namespace

    void launchClearParticleLoads(SphereStorage& spheres, cudaStream_t stream)
    {
        launchClearParticleLoads<SphereStorage>(spheres, stream);
    }

    void launchClearParticleLoads(LevelSetParticleStorage& levelSetParticles, cudaStream_t stream)
    {
        launchClearParticleLoads<LevelSetParticleStorage>(levelSetParticles, stream);
    }

    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        Real timeStep,
        cudaStream_t stream)
    {
        launchAssembleInteractionForces(
            spheres, interactions, particleMaterials, contactMaterials, bondMaterials,
            {}, {}, {}, timeStep, stream);
    }

    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real timeStep,
        cudaStream_t stream)
    {
        launchAssembleContactAndBondLoads(
            spheres, spheres,
            interactions.contacts(), interactions.bonds(),
            interactions.contactRanges(), contactMaterials, bondMaterials,
            minimumBoundary, domainLength, periodicAxes,
            &particleMaterials, timeStep, stream);
    }

    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        LevelSetParticleStorage& levelSetParticles,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        Real timeStep,
        cudaStream_t stream)
    {
        launchAssembleInteractionForces(
            spheres, levelSetParticles, interactions, particleMaterials, contactMaterials, bondMaterials,
            {}, {}, {}, timeStep, stream);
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
        const cuda::std::array<bool, 3>& periodicAxes,
        Real timeStep,
        cudaStream_t stream)
    {
        launchAssembleContactAndBondLoads(
            spheres, levelSetParticles,
            interactions.contacts(), interactions.bonds(),
            interactions.contactRanges(), contactMaterials, bondMaterials,
            minimumBoundary, domainLength, periodicAxes,
            &particleMaterials, timeStep, stream);
    }

    void launchAssembleInteractionForces(
        LevelSetParticleStorage& levelSetParticles,
        LevelSetInteractionStorage& interactions,
        const LevelSetContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        Real timeStep,
        cudaStream_t stream)
    {
        launchAssembleInteractionForces(
            levelSetParticles, interactions, contactMaterials, bondMaterials,
            {}, {}, {}, timeStep, stream);
    }

    void launchAssembleInteractionForces(
        LevelSetParticleStorage& levelSetParticles,
        LevelSetInteractionStorage& interactions,
        const LevelSetContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        Real timeStep,
        cudaStream_t stream)
    {
        launchAssembleContactAndBondLoads(
            levelSetParticles, levelSetParticles,
            interactions.contacts(), interactions.bonds(),
            interactions.nodeContactRanges(), contactMaterials, bondMaterials,
            minimumBoundary, domainLength, periodicAxes,
            nullptr, timeStep, stream);
    }
} // namespace fundem
