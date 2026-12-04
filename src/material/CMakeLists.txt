add_library(
    FunDEMGamma_material STATIC
    storage/BondMaterialStorage.cpp
    storage/LevelSetContactMaterialStorage.cpp
    storage/LinearContactMaterialStorage.cpp
    storage/ParticleMaterialStorage.cpp
    types/BondMaterial.cpp
    types/LevelSetContactMaterial.cpp
    types/LinearContactMaterial.cpp
    types/ParticleMaterial.cpp
)
add_library(FunDEMGamma::material ALIAS FunDEMGamma_material)

target_sources(
    FunDEMGamma_material
    PUBLIC
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES
            storage/BondMaterialStorage.h
            storage/LevelSetContactMaterialStorage.h
            storage/LinearContactMaterialStorage.h
            storage/ParticleMaterialStorage.h
            types/BondMaterial.h
            types/ContactDissipation.h
            types/LevelSetContactMaterial.h
            types/LinearContactMaterial.h
            types/ParticleMaterial.h
)

target_link_libraries(
    FunDEMGamma_material
    PUBLIC
        FunDEMGamma::data
        FunDEMGamma::math
)
