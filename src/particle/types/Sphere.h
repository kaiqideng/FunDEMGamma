/// @file Sphere.h
#pragma once

#include "RigidBody.h"
#include "data/DeviceLayout.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "math/Constants.h"

namespace fundem
{
    /// Homogeneous spherical DEM body with a particle material index.
    class Sphere : public RigidBody
    {
    public:
        /// Returns the sphere radius [m].
        constexpr Real radius() const noexcept
        {
            return radius_;
        }
        /// Returns the particle material row, or -1 for an unbound sphere.
        constexpr int particleMaterialIndex() const noexcept
        {
            return particleMaterialIndex_;
        }

        /// Requires valid rigid-body state, a finite positive radius and a nonnegative particle material index.
        /// The model checks the index against the size of its particle material table.
        bool isValid() const noexcept;

        /// Binds a particle material and recomputes mass and centroidal inertia from its density.
        /// @param particleMaterialStorage Host particle material table.
        /// @param radius Sphere radius [m].
        /// @param particleMaterialIndex Particle material table row.
        /// @throws std::out_of_range if particleMaterialStorage has no such row.
        void setRadiusAndParticleMaterialIndex(
            const ParticleMaterialStorage& particleMaterialStorage,
            Real radius,
            int particleMaterialIndex);

    private:
        using RigidBody::setMassAndInertia;

        Real radius_{0};        ///< Radius [m].
        int particleMaterialIndex_{-1}; ///< Particle material index, or -1 when unassigned.

    public:
        inline static constexpr auto k_radiusMember = &Sphere::radius_;
        using RadiusField = MemberField<&k_radiusMember>;
        inline static constexpr auto k_particleMaterialIndexMember = &Sphere::particleMaterialIndex_;
        using ParticleMaterialIndexField = MemberField<&k_particleMaterialIndexMember>;

        using Layout = RigidBody::Layout::Append<RadiusField, ParticleMaterialIndexField>;
    };
} // namespace fundem
