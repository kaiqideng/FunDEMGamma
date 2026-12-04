add_library(
    FunDEMGamma_particle STATIC
    storage/LevelSetParticleStorage.cpp
    storage/SphereStorage.cpp
    types/LevelSetParticle.cpp
    types/PointMass.cpp
    types/RigidBody.cpp
    types/Sphere.cpp
)
add_library(FunDEMGamma::particle ALIAS FunDEMGamma_particle)

target_sources(
    FunDEMGamma_particle
    PUBLIC
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES
            storage/LevelSetParticleStorage.h
            storage/SphereStorage.h
            types/LevelSetParticle.h
            types/PointMass.h
            types/RigidBody.h
            types/Sphere.h
)

target_link_libraries(
    FunDEMGamma_particle
    PUBLIC
        FunDEMGamma::data
        FunDEMGamma::material
        FunDEMGamma::math
    PRIVATE
        FunDEMGamma::geometry
)
