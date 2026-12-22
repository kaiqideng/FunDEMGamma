add_library(
    FunDEMGamma_spatialGrid STATIC
    storage/SpatialGridStorage.cpp
    types/GridCell.cpp
    types/SortedGridParticle.cpp
)
add_library(FunDEMGamma::spatialGrid ALIAS FunDEMGamma_spatialGrid)

if(FUNDEMGAMMA_ENABLE_CUDA)
    target_sources(FunDEMGamma_spatialGrid PRIVATE storage/SpatialGridStorage.cu)
endif()

target_sources(
    FunDEMGamma_spatialGrid
    PUBLIC
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES
            storage/GridCellStorage.h
            storage/SortedGridParticleStorage.h
            storage/SpatialGridStorage.h
            types/GridCell.h
            types/SortedGridParticle.h
)

target_link_libraries(
    FunDEMGamma_spatialGrid
    PUBLIC
        FunDEMGamma::data
        FunDEMGamma::math
        FunDEMGamma::particle
    PRIVATE
        FunDEMGamma::geometry
)
