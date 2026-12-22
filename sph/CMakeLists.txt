cmake_minimum_required(VERSION 3.24)

# Configure this directory separately with DPC++ to build the optional FP64 SYCL archive.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(FunDEMGammaSphArchive LANGUAGES CXX)
    if(WIN32 AND (CMAKE_CONFIGURATION_TYPES OR NOT CMAKE_BUILD_TYPE MATCHES "^(Release|RelWithDebInfo)$"))
        message(FATAL_ERROR "Build the Windows DPC++ archive with single-config Ninja and -DCMAKE_BUILD_TYPE=Release or RelWithDebInfo.")
    endif()
    set(sph_archive_only ON)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    set(CMAKE_CXX_STANDARD 17)
    set(BUILD_SHARED_LIBS OFF)
    find_package(CUDAToolkit 12.0 REQUIRED)
endif()

set(FUNDEMGAMMA_SPHINXSYS_SOURCE "" CACHE PATH "Source directory of the pinned SPHinXsys revision")
set(FUNDEMGAMMA_SPHINXSYS_BUILD_DIR "" CACHE PATH "Optional compatible prebuilt SPHinXsys reference build")
option(FUNDEMGAMMA_ENABLE_SPH_GPU "Enable NVIDIA SYCL fluid and CUDA DEM coupling" OFF)
if(FUNDEMGAMMA_ENABLE_SPH_GPU AND NOT sph_archive_only)
    if(NOT FUNDEMGAMMA_ENABLE_CUDA)
        message(FATAL_ERROR "FUNDEMGAMMA_ENABLE_SPH_GPU requires FUNDEMGAMMA_ENABLE_CUDA=ON.")
    endif()
    if(NOT FUNDEMGAMMA_SPHINXSYS_BUILD_DIR)
        message(FATAL_ERROR "Set FUNDEMGAMMA_SPHINXSYS_BUILD_DIR to a 3D FP64 SYCL build of the pinned SPHinXsys.")
    endif()
endif()

if(NOT FUNDEMGAMMA_SPHINXSYS_SOURCE)
    if(FUNDEMGAMMA_SPHINXSYS_BUILD_DIR OR sph_archive_only)
        message(FATAL_ERROR "Set FUNDEMGAMMA_SPHINXSYS_SOURCE to use a prebuilt SPHinXsys library.")
    endif()
    return()
endif()

file(REAL_PATH "${FUNDEMGAMMA_SPHINXSYS_SOURCE}" sphinxsys_source)
set(sphinxsys_revision fe6c7ea38f0163d509cfc03e24d66ce955891aad)
if(NOT EXISTS "${sphinxsys_source}/CMakeLists.txt")
    message(FATAL_ERROR "FUNDEMGAMMA_SPHINXSYS_SOURCE must point to SPHinXsys ${sphinxsys_revision}.")
endif()

# Verify the pinned source content for both Git checkouts and extracted archives.
file(GLOB_RECURSE sphinxsys_files CONFIGURE_DEPENDS LIST_DIRECTORIES FALSE RELATIVE "${sphinxsys_source}"
    "${sphinxsys_source}/src/*" "${sphinxsys_source}/cmake/*")
list(APPEND sphinxsys_files CMakeLists.txt PythonScriptStore/RegressionTest/regression_test_base_tool.py)
list(SORT sphinxsys_files)
set(sphinxsys_manifest "")
foreach(source_file IN LISTS sphinxsys_files)
    file(SHA256 "${sphinxsys_source}/${source_file}" source_digest)
    string(APPEND sphinxsys_manifest "${source_file}:${source_digest}\n")
endforeach()
string(SHA256 sphinxsys_digest "${sphinxsys_manifest}")
if(NOT sphinxsys_digest STREQUAL "401b433625c1f4ad74447ffcb7e94274e50af1b1e16a8477071dea6ae16152a3")
    message(FATAL_ERROR "SPHinXsys source does not match the pinned revision ${sphinxsys_revision}.")
endif()

set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
set(SPHINXSYS_2D OFF)
set(SPHINXSYS_3D ON)
set(SPHINXSYS_BUILD_TESTS OFF)
set(SPHINXSYS_DEVELOPER_MODE OFF)
set(SPHINXSYS_USE_FLOAT OFF)
set(SPHINXSYS_USE_VTK OFF)
set(SPHINXSYS_USE_SYCL OFF)
set(SPHINXSYS_USE_ONEDPL OFF)

if(sph_archive_only OR FUNDEMGAMMA_ENABLE_SPH_GPU)
    include(SphGpu.cmake)
endif()
if(sph_archive_only)
    if(WIN32)
        # Some vcpkg releases propagate this MSVC switch to every consumer.
        find_package(spdlog CONFIG REQUIRED)
        get_property(spdlog_flags TARGET spdlog::spdlog_header_only PROPERTY INTERFACE_COMPILE_OPTIONS)
        list(REMOVE_ITEM spdlog_flags /Zc:__cplusplus)
        set_property(TARGET spdlog::spdlog_header_only PROPERTY INTERFACE_COMPILE_OPTIONS "${spdlog_flags}")
    endif()
    set(SPHINXSYS_USE_ONEDPL ON)
    add_subdirectory("${sphinxsys_source}" upstream)
    fundemgamma_build_sycl_archive()
    return()
endif()
add_subdirectory("${sphinxsys_source}" "${CMAKE_CURRENT_BINARY_DIR}/sphinxsys" EXCLUDE_FROM_ALL)

set(sphinxsys_library SPHinXsys::sphinxsys_3d)
if(FUNDEMGAMMA_ENABLE_SPH_GPU)
    fundemgamma_import_sycl_backend()
elseif(FUNDEMGAMMA_SPHINXSYS_BUILD_DIR)
    set(prebuilt_cache "${FUNDEMGAMMA_SPHINXSYS_BUILD_DIR}/CMakeCache.txt")
    set(prebuilt_archive
        "${FUNDEMGAMMA_SPHINXSYS_BUILD_DIR}/upstream/src/${CMAKE_STATIC_LIBRARY_PREFIX}sphinxsys_3d${CMAKE_STATIC_LIBRARY_SUFFIX}")
    if(NOT EXISTS "${prebuilt_cache}" OR NOT EXISTS "${prebuilt_archive}")
        message(FATAL_ERROR "The SPHinXsys reference build needs a CMake cache and its native 3D archive.")
    endif()

    file(STRINGS "${prebuilt_cache}" prebuilt_source REGEX "^SPHinXsys_SOURCE_DIR:STATIC=")
    string(REGEX REPLACE "^SPHinXsys_SOURCE_DIR:STATIC=" "" prebuilt_source "${prebuilt_source}")
    file(REAL_PATH "${prebuilt_source}" prebuilt_source)
    file(STRINGS "${prebuilt_cache}" prebuilt_compiler REGEX "^CMAKE_CXX_COMPILER:FILEPATH=")
    string(REGEX REPLACE "^CMAKE_CXX_COMPILER:FILEPATH=" "" prebuilt_compiler "${prebuilt_compiler}")
    file(REAL_PATH "${prebuilt_compiler}" prebuilt_compiler)
    file(REAL_PATH "${CMAKE_CXX_COMPILER}" compiler)
    if(NOT prebuilt_source STREQUAL sphinxsys_source OR NOT prebuilt_compiler STREQUAL compiler)
        message(FATAL_ERROR "The prebuilt SPHinXsys library uses a different source directory or C++ compiler.")
    endif()
    foreach(option IN ITEMS SPHINXSYS_3D SPHINXSYS_USE_FLOAT SPHINXSYS_USE_SYCL SPHINXSYS_USE_ONEDPL SPHINXSYS_USE_VTK)
        file(STRINGS "${prebuilt_cache}" prebuilt_option REGEX "^${option}:BOOL=${${option}}$")
        if(NOT prebuilt_option)
            message(FATAL_ERROR "The prebuilt SPHinXsys library needs ${option}=${${option}}.")
        endif()
    endforeach()

    # Keep the upstream target's headers, definitions, and transitive libraries.
    get_target_property(sphinxsys_includes sphinxsys_3d INTERFACE_INCLUDE_DIRECTORIES)
    get_target_property(sphinxsys_definitions sphinxsys_3d INTERFACE_COMPILE_DEFINITIONS)
    add_library(FunDEMGamma_prebuiltSphinxsys STATIC IMPORTED)
    set_target_properties(FunDEMGamma_prebuiltSphinxsys PROPERTIES
        IMPORTED_LOCATION "${prebuilt_archive}"
        INTERFACE_INCLUDE_DIRECTORIES "${sphinxsys_includes}"
        INTERFACE_COMPILE_DEFINITIONS "${sphinxsys_definitions}")
    target_link_libraries(FunDEMGamma_prebuiltSphinxsys INTERFACE sphinxsys_lib)
    set(sphinxsys_library FunDEMGamma_prebuiltSphinxsys)
endif()

if(NOT FUNDEMGAMMA_ENABLE_SPH_GPU)
    add_library(FunDEMGamma_sphBackend OBJECT SPHBackend.cpp)
    target_include_directories(FunDEMGamma_sphBackend PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(FunDEMGamma_sphBackend PRIVATE FunDEMGamma::math ${sphinxsys_library})
    set(sph_backend $<TARGET_OBJECTS:FunDEMGamma_sphBackend>)
endif()

add_library(FunDEMGamma_sphCoupling STATIC
    ${sph_backend}
    output/SPHOutput.cpp
    solver/SPHDEMSolver.cpp
    solver/SPHDEMSolverCpu.cpp
    wall/SPHWallNormals.cpp
    wall/sphWallSampling.cpp)
add_library(FunDEMGamma::sphCoupling ALIAS FunDEMGamma_sphCoupling)

target_sources(FunDEMGamma_sphCoupling PUBLIC
    FILE_SET public_headers TYPE HEADERS
    BASE_DIRS "${PROJECT_SOURCE_DIR}"
    FILES SPHTypes.h SPHBackend.h SPHFastStartData.h output/SPHFastStart.h solver/SPHDEMSolver.h)
target_link_libraries(FunDEMGamma_sphCoupling
    PUBLIC FunDEMGamma::solver
    PRIVATE "$<LINK_ONLY:${sphinxsys_library}>")
if(FUNDEMGAMMA_ENABLE_SPH_GPU)
    add_dependencies(FunDEMGamma_sphCoupling FunDEMGamma_sphBackend)
    target_sources(FunDEMGamma_sphCoupling PRIVATE solver/SPHDEMSolverGpu.cu)
    target_compile_definitions(FunDEMGamma_sphCoupling PUBLIC FUNDEMGAMMA_SPH_HAS_GPU=1)
    target_link_libraries(FunDEMGamma_sphCoupling PRIVATE CUDA::cudart CUDA::cuda_driver)
endif()
if(TARGET FunDEMGamma::output)
    target_sources(FunDEMGamma_sphCoupling PRIVATE output/SPHAnimationScene.cpp output/SPHFastStart.cpp)
    target_link_libraries(FunDEMGamma_sphCoupling PRIVATE FunDEMGamma::output)
    target_compile_definitions(FunDEMGamma_sphCoupling PRIVATE FUNDEMGAMMA_SPH_HAS_HDF5)
endif()
if(FUNDEMGAMMA_ENABLE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(FunDEMGamma_sphCoupling PRIVATE OpenMP::OpenMP_CXX)
endif()

if(FUNDEMGAMMA_BUILD_EXAMPLES)
    add_subdirectory(example)
endif()
