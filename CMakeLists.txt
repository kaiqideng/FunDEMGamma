cmake_minimum_required(VERSION 3.24)

project(
    FunDEMGamma
    DESCRIPTION "CPU/GPU discrete element method core"
    LANGUAGES CXX
)

if(PROJECT_IS_TOP_LEVEL)
    option(CMAKE_EXPORT_COMPILE_COMMANDS "Export compiler invocations for code navigation" ON)
endif()

option(FUNDEMGAMMA_ENABLE_CUDA "Build the CUDA and Hybrid backends" ON)
option(FUNDEMGAMMA_ENABLE_OPENMP "Enable OpenMP for host parallelism when available" ON)
option(FUNDEMGAMMA_BUILD_EXAMPLES "Configure FunDEMGamma examples" ${PROJECT_IS_TOP_LEVEL})
option(FUNDEMGAMMA_BUILD_TUTORIALS "Configure FunDEMGamma tutorials" ${PROJECT_IS_TOP_LEVEL})
option(FUNDEMGAMMA_BUILD_VALIDATIONS "Configure FunDEMGamma validation cases" ${PROJECT_IS_TOP_LEVEL})

if(FUNDEMGAMMA_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    find_package(CCCL CONFIG REQUIRED COMPONENTS libcudacxx HINTS "${CUDAToolkit_LIBRARY_DIR}/cmake/cccl")
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()

if(FUNDEMGAMMA_ENABLE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
endif()

set(FUNDEMGAMMA_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")

add_subdirectory(src)
add_subdirectory(sph)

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
        FunDEMGamma::solver
)

if(FUNDEMGAMMA_ENABLE_CUDA)
    target_link_libraries(FunDEMGamma INTERFACE FunDEMGamma::gpu)
endif()

if(FUNDEMGAMMA_BUILD_EXAMPLES AND FUNDEMGAMMA_ENABLE_CUDA)
    add_subdirectory(examples)
endif()

if(FUNDEMGAMMA_BUILD_TUTORIALS)
    add_subdirectory(tutorial)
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
