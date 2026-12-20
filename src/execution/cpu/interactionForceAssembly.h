/// @file interactionForceAssembly.h
#pragma once

#include "interaction/storage/LevelSetInteractionStorage.h"
#include "math/FixedArray.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "material/storage/BondMaterialStorage.h"
#include "material/storage/LevelSetContactMaterialStorage.h"
#include "material/storage/LinearContactMaterialStorage.h"
#include "material/storage/ParticleMaterialStorage.h"

namespace fundem
{
    /// Clears accumulated world force and torque on every host sphere, including fixed spheres.
    /// @param[in,out] spheres Particle table whose accumulated loads are reset.
    void launchClearParticleLoads(SphereStorage& spheres);

    /// Clears accumulated world force and torque on every host level-set particle, including fixed particles.
    /// @param[in,out] levelSetParticles Particle table whose accumulated loads are reset.
    void launchClearParticleLoads(LevelSetParticleStorage& levelSetParticles);

    /// Evaluates sphere-sphere contacts and bonds and adds their current loads to both spheres.
    /// @param[in,out] spheres Sphere poses and velocities supply the response and their loads accumulate this step.
    /// @param[in,out] interactions Current contact and bond responses, including their histories.
    /// @param timeStep Integration interval [s].
    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        Real timeStep);

    /// Evaluates periodic sphere–sphere contacts and adds contact and ordinary bond loads.
    /// @param minimumBoundary Lower domain corner [m].
    /// @param domainLength Domain lengths [m].
    /// @param periodicAxes Periodic axes in x, y, z order.
    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real timeStep);

    /// Evaluates mixed contacts and bonds and adds their current loads to the spheres and level-set particles.
    /// @param[in,out] spheres Sphere poses and velocities supply the response and their loads accumulate this step.
    /// @param[in,out] levelSetParticles Level-set particle states and their accumulated force and torque.
    /// @param[in,out] interactions Current contact and bond responses, including their histories.
    /// @param timeStep Integration interval [s].
    void launchAssembleInteractionForces(
        SphereStorage& spheres,
        LevelSetParticleStorage& levelSetParticles,
        SphereRelatedInteractionStorage& interactions,
        const ParticleMaterialStorage& particleMaterials,
        const LinearContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        Real timeStep);

    /// Evaluates periodic sphere–level-set contacts and adds contact and ordinary bond loads.
    /// @param minimumBoundary Lower domain corner [m].
    /// @param domainLength Domain lengths [m].
    /// @param periodicAxes Periodic axes in x, y, z order.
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
        Real timeStep);

    /// Evaluates nodal contacts and particle bonds and adds their current loads to both level-set particles.
    /// @param[in,out] levelSetParticles Level-set particle states and their accumulated force and torque.
    /// @param[in,out] interactions Current contact and bond responses, including their histories.
    /// @param timeStep Integration interval [s].
    void launchAssembleInteractionForces(
        LevelSetParticleStorage& levelSetParticles,
        LevelSetInteractionStorage& interactions,
        const LevelSetContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        Real timeStep);

    /// Evaluates periodic level-set node contacts and adds contact and ordinary bond loads.
    /// @param minimumBoundary Lower domain corner [m].
    /// @param domainLength Domain lengths [m].
    /// @param periodicAxes Periodic axes in x, y, z order.
    void launchAssembleInteractionForces(
        LevelSetParticleStorage& levelSetParticles,
        LevelSetInteractionStorage& interactions,
        const LevelSetContactMaterialStorage& contactMaterials,
        const BondMaterialStorage& bondMaterials,
        const Vec3& minimumBoundary,
        const Vec3& domainLength,
        const FixedArray<bool, 3>& periodicAxes,
        Real timeStep);
} // namespace fundem
