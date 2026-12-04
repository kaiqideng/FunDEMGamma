/// @file LevelSetParticle.h
#pragma once

#include "RigidBody.h"
#include "data/DeviceLayout.h"
#include "material/storage/ParticleMaterialStorage.h"

namespace fundem
{
    class GeometryStorage;

    /// Rigid DEM particle referencing a shared level-set geometry and particle material by index.
    class LevelSetParticle : public RigidBody
    {
    public:
        /// Returns the shared geometry row, or -1 when unbound.
        constexpr int geometryIndex() const noexcept
        {
            return geometryIndex_;
        }
        /// Returns the particle material row, or -1 when unbound.
        constexpr int particleMaterialIndex() const noexcept
        {
            return particleMaterialIndex_;
        }

        /// Requires valid rigid-body state and nonnegative geometry and particle material indices.
        /// The model checks both indices against the sizes of their respective tables.
        bool isValid() const noexcept;

        /// Binds the geometry and particle material together and updates mass and centroidal inertia.
        /// A geometry with zero volume and zero inertia gives the particle infinite mass.
        /// @param geometryStorage Host table containing the shared geometry.
        /// @param particleMaterialStorage Host table containing the particle material and its density.
        /// @param geometryIndex Row in geometryStorage.
        /// @param particleMaterialIndex Row in particleMaterialStorage.
        /// @throws std::out_of_range if either table has no such row.
        void setGeometryAndParticleMaterialIndices(
            const GeometryStorage& geometryStorage,
            const ParticleMaterialStorage& particleMaterialStorage,
            int geometryIndex,
            int particleMaterialIndex);

    private:
        using RigidBody::setMassAndInertia;

        int geometryIndex_{-1}; ///< Shared geometry index, or -1 when unassigned.
        int particleMaterialIndex_{-1}; ///< Particle material index, or -1 when unassigned.

    public:
        inline static constexpr auto k_geometryIndexMember = &LevelSetParticle::geometryIndex_;
        using GeometryIndexField = MemberField<&k_geometryIndexMember>;
        inline static constexpr auto k_particleMaterialIndexMember = &LevelSetParticle::particleMaterialIndex_;
        using ParticleMaterialIndexField = MemberField<&k_particleMaterialIndexMember>;

        using Layout = RigidBody::Layout::Append<GeometryIndexField, ParticleMaterialIndexField>;
    };
} // namespace fundem
