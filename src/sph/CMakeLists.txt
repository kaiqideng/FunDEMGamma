add_library(
    FunDEMGamma_sph STATIC
    ../execution/cpu/SPHNeighborhood.cpp
    ../execution/cpu/SPHWallNeighborhood.cpp
    ../execution/cpu/SPHWallSampler.cpp
    ../particle/storage/SPHParticleStorage.cpp
    ../particle/storage/SPHWallParticleStorage.cpp
    ../particle/types/SPHParameters.cpp
    ../particle/types/SPHParticle.cpp
    ../particle/types/SPHWallParticle.cpp
    ../solver/SPHSolver.cpp
    ../solver/SPHSolverCpu.cpp
    ../execution/cpu/SPHWallBoundaryCpu.cpp
)
add_library(FunDEMGamma::sph ALIAS FunDEMGamma_sph)

target_sources(
    FunDEMGamma_sph
    PUBLIC
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES
            ../execution/cpu/SPHNeighborhood.h
            ../execution/cpu/SPHWallNeighborhood.h
            ../execution/cpu/SPHWallSampler.h
            ../execution/sharedCore/SPHAcousticPair.h
            ../execution/sharedCore/sphFluidFunction.h
            ../execution/sharedCore/sphWallFunction.h
            ../particle/storage/SPHParticleStorage.h
            ../particle/storage/SPHWallParticleStorage.h
            ../particle/types/SPHParameters.h
            ../particle/types/SPHParticle.h
            ../particle/types/SPHWallParticle.h
            ../solver/SPHSolver.h
            ../solver/SPHSolverCpu.h
            ../execution/sharedCore/SPHWallBodyMotion.h
            ../execution/cpu/SPHWallBoundaryCpu.h
)

target_link_libraries(
    FunDEMGamma_sph
    PUBLIC
        FunDEMGamma::data
        FunDEMGamma::geometry
        FunDEMGamma::math
        FunDEMGamma::particle
)

add_library(FunDEMGamma_sphCoupling STATIC ../solver/SPHDEMSolverCpu.cpp)
add_library(FunDEMGamma::sphCoupling ALIAS FunDEMGamma_sphCoupling)

target_sources(
    FunDEMGamma_sphCoupling
    PUBLIC
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES ../solver/SPHDEMSolverCpu.h
)

target_link_libraries(FunDEMGamma_sphCoupling PUBLIC FunDEMGamma::sph FunDEMGamma::solver)

function(fundemgamma_register_sph_coupling_tests)
    if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
        add_executable(sphCouplingCpu "${PROJECT_SOURCE_DIR}/tests/solver/sphCouplingCpu.cpp")
        target_link_libraries(sphCouplingCpu PRIVATE FunDEMGamma::sphCoupling)
        target_compile_options(sphCouplingCpu PRIVATE -UNDEBUG)
        add_test(NAME sphCouplingCpu COMMAND sphCouplingCpu)
        set_tests_properties(sphCouplingCpu PROPERTIES LABELS CPU)
    endif()
endfunction()

# The root directory enables CTest after loading the SPH target.
cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}" CALL fundemgamma_register_sph_coupling_tests)

if(FUNDEMGAMMA_BUILD_VALIDATIONS)
    foreach(case_name IN ITEMS sphStaticWaterTankCpu sphFloatingBodyCpu)
        add_executable("${case_name}" "${PROJECT_SOURCE_DIR}/validation/sphCoupling/${case_name}.cpp")
        target_link_libraries("${case_name}" PRIVATE FunDEMGamma::sphCoupling)
    endforeach()
endif()
