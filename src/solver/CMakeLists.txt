add_library(
    FunDEMGamma_solver STATIC
    DEMSolver.cpp
    DEMSolverCpu.cpp
)
add_library(FunDEMGamma::solver ALIAS FunDEMGamma_solver)

target_sources(
    FunDEMGamma_solver
    PUBLIC
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES
            DEMSolver.h
)

target_link_libraries(
    FunDEMGamma_solver
    PUBLIC
        FunDEMGamma::data
        FunDEMGamma::geometry
        FunDEMGamma::interaction
        FunDEMGamma::material
        FunDEMGamma::math
        FunDEMGamma::particle
        FunDEMGamma::spatialGrid
    PRIVATE
        FunDEMGamma::execution
)

if(FUNDEMGAMMA_ENABLE_CUDA)
    target_sources(FunDEMGamma_solver PRIVATE DEMSolverGpu.cu DEMSolverHybrid.cpp)
    target_link_libraries(FunDEMGamma_solver PRIVATE FunDEMGamma::gpu)
endif()

if(TARGET FunDEMGamma::output)
    target_sources(FunDEMGamma_solver PRIVATE ../data/FastStart.cpp)
    target_link_libraries(FunDEMGamma_solver PRIVATE FunDEMGamma::output)
    target_compile_definitions(FunDEMGamma_solver PRIVATE FUNDEMGAMMA_SOLVER_HAS_HDF5)
endif()

if(FUNDEMGAMMA_ENABLE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(FunDEMGamma_solver PRIVATE OpenMP::OpenMP_CXX)
endif()
