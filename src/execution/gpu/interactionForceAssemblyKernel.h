/// @file interactionForceAssemblyKernel.h
#pragma once

#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "material/storage/BondMaterialStorage.h"
#include "material/storage/LevelSetContactMaterialStorage.h"
#include "material/storage/LinearContactMaterialStorage.h"
#include "material/storage/ParticleMaterialStorage.h"

#include <cuda/std/array>

namespace fundem
{
    /// Clears accumulated world force and torque once before assembling a new load step.
    /// @param[in,out] spheres Particle table whose accumulated loads are reset.
    /// @param stream Stream receiving the clear kernel.
    void launchClearParticleLoads(SphereStorage& spheres, cudaStream_t stream);

    /// Clears accumulated world force and torque on every level-set particle.
    /// @param[in,out] levelSetParticles Particle table whose accumulated loads are reset.
    /// @param stream Stream receiving the clear kernel.
    void launchClearParticleLoads(LevelSetParticleStorage& levelSetParticles, cudaStream_t stream);

    /// Updates sphere-sphere contact and bond responses and adds their new loads to both endpoints.
    /// Pass the active contact count returned by the current sphere-sphere detection.
    /// Contact materials use unorderedPairIndex of the endpoint materials. Each bond selects its own bond material row.
    /// @param[in,out] spheres Sphere poses and velocities supply the response and their loads accumulate this step.
    /// @param[in,out] interactions Current contact and bond responses, including their histories.
    /// @param activeContactCount Current active prefix of the device contact table.
    /// @param timeStep Integration interval [s].
    /// @param stream Stream receiving assembly kernels. The call enqueues device work.
    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        int activeContactCount,
        Real timeStep,
        cudaStream_t stream);

    /// Evaluates periodic sphere–sphere contacts and adds contact and ordinary bond loads.
    /// @param minimumBoundary Lower domain corner [m].
    /// @param domainLength Domain lengths [m].
    /// @param periodicAxes Periodic axes in x, y, z order.
    /// @param stream Stream receiving the contact and bond kernels.
    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        int activeContactCount,
        Real timeStep,
        cudaStream_t stream);

    /// Updates mixed contact and bond responses and applies their loads with the sphere as master.
    /// Pass the active contact count returned by the current sphere-level-set detection.
    /// @param[in,out] spheres Sphere poses and velocities supply the response and their loads accumulate this step.
    /// @param[in,out] levelSetParticles Level-set particle states and their accumulated force and torque.
    /// @param[in,out] interactions Current contact and bond responses, including their histories.
    /// @param activeContactCount Current active prefix of the device contact table.
    /// @param timeStep Integration interval [s].
    /// @param stream Stream receiving assembly kernels. The call enqueues device work.
    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        LevelSetParticleStorage& levelSetParticles,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        int activeContactCount,
        Real timeStep,
        cudaStream_t stream);

    /// Evaluates periodic sphere–level-set contacts and adds contact and ordinary bond loads.
    /// @param minimumBoundary Lower domain corner [m].
    /// @param domainLength Domain lengths [m].
    /// @param periodicAxes Periodic axes in x, y, z order.
    /// @param stream Stream receiving the contact and bond kernels.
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
        int activeContactCount,
        Real timeStep,
        cudaStream_t stream);

    /// Updates nodal contact and level-set bond responses and adds their new loads to both particles.
    /// Pass the active nodal contact count returned by the current level-set detection.
    /// @param[in,out] levelSetParticles Level-set particle states and their accumulated force and torque.
    /// @param[in,out] interactions Current contact and bond responses, including their histories.
    /// @param activeContactCount Current active prefix of the device contact table.
    /// @param timeStep Integration interval [s].
    /// @param stream Stream receiving assembly kernels. The call enqueues device work.
    void launchAssembleInteractionForces(
        LevelSetParticleStorage& levelSetParticles,
        LevelSetInteractionStorage& interactions,
        const LevelSetContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        int activeContactCount,
        Real timeStep,
        cudaStream_t stream);

    /// Evaluates periodic level-set node contacts and adds contact and ordinary bond loads.
    /// @param minimumBoundary Lower domain corner [m].
    /// @param domainLength Domain lengths [m].
    /// @param periodicAxes Periodic axes in x, y, z order.
    /// @param stream Stream receiving the contact and bond kernels.
    void launchAssembleInteractionForces(
        LevelSetParticleStorage& levelSetParticles,
        LevelSetInteractionStorage& interactions,
        const LevelSetContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const cuda::std::array<bool, 3>& periodicAxes,
        int activeContactCount,
        Real timeStep,
        cudaStream_t stream);
} // namespace fundem
