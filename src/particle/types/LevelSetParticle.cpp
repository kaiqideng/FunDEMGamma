/// @file LevelSetParticle.cpp
#include "LevelSetParticle.h"

#include "geometry/storage/GeometryStorage.h"
#include "geometry/types/LevelSetGeometry.h"
#include "material/types/ParticleMaterial.h"
#include "math/Constants.h"
#include "math/Mat3.h"

#include <cstddef>

namespace fundem
{
    bool LevelSetParticle::isValid() const noexcept
    {
        return RigidBody::isValid() && geometryIndex_ >= 0 && particleMaterialIndex_ >= 0;
    }

    void LevelSetParticle::setGeometryAndParticleMaterialIndices(
        const GeometryStorage& geometryStorage,
        const ParticleMaterialStorage& particleMaterialStorage,
        int geometryIndex,
        int particleMaterialIndex)
    {
        const LevelSetGeometry& geometry = geometryStorage.geometry(static_cast<std::size_t>(geometryIndex));
        const ParticleMaterial& particleMaterial =
            particleMaterialStorage.host(static_cast<std::size_t>(particleMaterialIndex));
        if (geometry.volume() == 0)
        {
            setInfiniteMass();
        }
        else
        {
            const Real density = particleMaterial.density();
            const Real mass = density * geometry.volume();
            const Mat3 inertiaTensor = density * geometry.unitDensityInertiaTensor();
            setMassAndInertia(inertiaTensor, mass);
        }
        geometryIndex_ = geometryIndex;
        particleMaterialIndex_ = particleMaterialIndex;
    }
} // namespace fundem
