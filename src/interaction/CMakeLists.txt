add_library(
    FunDEMGamma_interaction STATIC
    storage/BondStorage.cpp
    storage/LevelSetInteractionStorage.cpp
    storage/LevelSetParticleSurfaceNodeNeighborStorage.cpp
    storage/SphereRelatedInteractionStorage.cpp
    storage/SphereRelatedVerletStorage.cpp
    types/Bond.cpp
    types/Contact.cpp
    types/GlobalSurfaceNode.cpp
    types/LevelSetContact.cpp
    types/LevelSetContactHistory.cpp
    types/LevelSetParticleNeighbor.cpp
    types/NeighborRange.cpp
    types/SphereRelatedContact.cpp
    types/SphereRelatedContactHistory.cpp
)
add_library(FunDEMGamma::interaction ALIAS FunDEMGamma_interaction)

if(FUNDEMGAMMA_ENABLE_CUDA)
    target_sources(
        FunDEMGamma_interaction PRIVATE
        storage/contactHistoryKernel.cu
        types/NeighborRange.cu
    )
endif()

target_sources(
    FunDEMGamma_interaction
    PUBLIC
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES
            storage/BondStorage.h
            storage/ContactHistoryRangeStorage.h
            storage/GlobalSurfaceNodeStorage.h
            storage/LevelSetContactHistoryStorage.h
            storage/LevelSetContactStorage.h
            storage/LevelSetInteractionStorage.h
            storage/LevelSetParticleNeighborStorage.h
            storage/LevelSetParticleSurfaceNodeNeighborStorage.h
            storage/NeighborRangeStorage.h
            storage/SphereRelatedContactHistoryStorage.h
            storage/SphereRelatedContactStorage.h
            storage/SphereRelatedInteractionStorage.h
            storage/SphereSphereVerletStorage.h
            storage/SphereRelatedVerletStorage.h
            types/Bond.h
            types/Contact.h
            types/GlobalSurfaceNode.h
            types/LevelSetContact.h
            types/LevelSetContactCandidate.h
            types/LevelSetContactHistory.h
            types/LevelSetParticleNeighbor.h
            types/LevelSetParticleVerletReferencePose.h
            types/NeighborRange.h
            types/SphereRelatedContact.h
            types/SphereRelatedContactHistory.h
)

target_link_libraries(
    FunDEMGamma_interaction
    PUBLIC
        FunDEMGamma::data
        FunDEMGamma::material
        FunDEMGamma::math
        FunDEMGamma::particle
    PRIVATE
        FunDEMGamma::geometry
)

if(FUNDEMGAMMA_ENABLE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(FunDEMGamma_interaction PRIVATE OpenMP::OpenMP_CXX)
endif()
