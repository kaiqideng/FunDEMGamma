add_library(
    FunDEMGamma_execution STATIC
    cpu/contactSearch.cpp
    cpu/contactSearchInternal.h
    cpu/levelSetLevelSetContactSearch.cpp
    cpu/sphereLevelSetContactSearch.cpp
    cpu/sphereSphereContactSearch.cpp
    cpu/interactionForceAssembly.cpp
    cpu/motionIntegration.cpp
    cpu/updateParticleSpatialGridCellMapping.cpp
)
add_library(FunDEMGamma::execution ALIAS FunDEMGamma_execution)

target_sources(
    FunDEMGamma_execution
    PUBLIC
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES
            cpu/contactSearch.h
            cpu/interactionForceAssembly.h
            cpu/motionIntegration.h
            cpu/updateParticleSpatialGridCellMapping.h
            sharedCore/bondFunction.h
            sharedCore/contactDetection.h
            sharedCore/contactFunction.h
            sharedCore/levelSetParticleVerlet.h
            sharedCore/motionFunction.h
            sharedCore/periodicBoundary.h
            sharedCore/periodicGridSearch.h
)

target_link_libraries(
    FunDEMGamma_execution
    PUBLIC
        FunDEMGamma::geometry
        FunDEMGamma::interaction
        FunDEMGamma::material
        FunDEMGamma::math
        FunDEMGamma::particle
        FunDEMGamma::spatialGrid
)

if(FUNDEMGAMMA_ENABLE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(FunDEMGamma_execution PRIVATE OpenMP::OpenMP_CXX)
endif()

if(FUNDEMGAMMA_ENABLE_CUDA)
    add_subdirectory(gpu)
endif()
