/// @file Sphere.cpp
#include "Sphere.h"

#include "material/storage/ParticleMaterialStorage.h"
#include "material/types/ParticleMaterial.h"
#include "math/Constants.h"
#include "math/Mat3.h"
#include "math/Vec3.h"

#include <cstddef>

namespace fundem
{
    bool Sphere::isValid() const noexcept
    {
        return RigidBody::isValid() && isFinite(radius_) && radius_ > 0 && particleMaterialIndex_ >= 0;
    }

    void Sphere::setRadiusAndParticleMaterialIndex(
        const ParticleMaterialStorage& particleMaterialStorage,
        Real radius,
        int particleMaterialIndex)
    {
        const ParticleMaterial& particleMaterial =
            particleMaterialStorage.host(static_cast<std::size_t>(particleMaterialIndex));

        const Real volume = (4.0 / 3.0) * k_pi * radius * radius * radius;
        const Real mass = particleMaterial.density() * volume;
        const Real momentOfInertia = (2.0 / 5.0) * mass * radius * radius;
        const Mat3 inertiaTensor = Mat3::diagonal(Vec3(momentOfInertia));
        setMassAndInertia(inertiaTensor, mass);
        radius_ = radius;
        particleMaterialIndex_ = particleMaterialIndex;
    }
} // namespace fundem
