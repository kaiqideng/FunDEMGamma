add_library(
    FunDEMGamma_gpu STATIC
    CudaSolverGraph.cu
    contactSearchKernel.cu
    contactSearchDevice.h
    sphereSphereContactSearchKernel.cu
    sphereLevelSetContactSearchKernel.cu
    levelSetLevelSetContactSearchKernel.cu
    interactionForceAssemblyKernel.cu
    motionIntegrationKernel.cu
    updateParticleSpatialGridCellMappingKernel.cu
)
add_library(FunDEMGamma::gpu ALIAS FunDEMGamma_gpu)

target_sources(
    FunDEMGamma_gpu
    PUBLIC
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES
            CudaSolverGraph.h
            contactSearchKernel.h
            interactionForceAssemblyKernel.h
            motionIntegrationKernel.h
            updateParticleSpatialGridCellMappingKernel.h
)

target_link_libraries(
    FunDEMGamma_gpu
    PUBLIC
        FunDEMGamma::execution
        FunDEMGamma::geometry
        FunDEMGamma::interaction
        FunDEMGamma::material
        FunDEMGamma::math
        FunDEMGamma::particle
        FunDEMGamma::spatialGrid
    PRIVATE
        FunDEMGamma::data
)
