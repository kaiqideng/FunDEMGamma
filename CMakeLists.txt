cmake_minimum_required(VERSION 3.24)

project(
    FunDEMGamma
    DESCRIPTION "CPU/GPU discrete element method core"
    LANGUAGES CXX CUDA
)

if(PROJECT_IS_TOP_LEVEL)
    option(CMAKE_EXPORT_COMPILE_COMMANDS "Export compiler invocations for code navigation" ON)
endif()

option(FUNDEMGAMMA_ENABLE_OPENMP "Enable OpenMP for host parallelism when available" ON)
option(FUNDEMGAMMA_BUILD_EXAMPLES "Configure FunDEMGamma examples" ${PROJECT_IS_TOP_LEVEL})
option(FUNDEMGAMMA_BUILD_VALIDATIONS "Configure FunDEMGamma validation cases" ${PROJECT_IS_TOP_LEVEL})

find_package(CUDAToolkit REQUIRED)
if(FUNDEMGAMMA_ENABLE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
endif()

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
set(FUNDEMGAMMA_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")

add_subdirectory(src)

add_library(FunDEMGamma INTERFACE)
add_library(FunDEMGamma::FunDEMGamma ALIAS FunDEMGamma)
target_link_libraries(
    FunDEMGamma
    INTERFACE
        FunDEMGamma::math
        FunDEMGamma::data
        FunDEMGamma::material
        FunDEMGamma::geometry
        FunDEMGamma::particle
        FunDEMGamma::interaction
        FunDEMGamma::spatialGrid
        FunDEMGamma::execution
        FunDEMGamma::gpu
        FunDEMGamma::solver
)

if(FUNDEMGAMMA_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(FUNDEMGAMMA_BUILD_VALIDATIONS)
    add_subdirectory(validation)
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
    if(BUILD_TESTING)
        add_subdirectory(tests)
    endif()
endif()
