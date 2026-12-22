# The DEM project retains its C++ compiler and NVCC. Only the fluid translation unit
# and its device link use the DPC++ installation that compiled the external archive.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CUDA_ARCHITECTURES MATCHES "^[0-9]+$")
    message(FATAL_ERROR "SPH GPU requires Linux/WSL and a single numeric CMAKE_CUDA_ARCHITECTURES value.")
endif()
get_filename_component(cuda_root "${CUDAToolkit_BIN_DIR}" DIRECTORY)
set(sycl_target nvptx64-nvidia-cuda)
set(sycl_flags -fsycl "-fsycl-targets=${sycl_target}" "--cuda-path=${cuda_root}" -Wno-unknown-cuda-version
    "-Xsycl-target-backend=${sycl_target}" "--cuda-gpu-arch=sm_${CMAKE_CUDA_ARCHITECTURES}")
set(sycl_compile_flags -include oneapi/dpl/numeric -Xarch_device -mlong-double-64)

function(fundemgamma_build_sycl_archive)
    # The pinned upstream's SYCL switch forces float and rejects open-source DPC++.
    # Add its native device sources and flags to its FP64 3D target instead.
    find_package(oneDPL CONFIG REQUIRED)
    include(CheckCXXSourceCompiles)
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${sycl_flags})
    check_cxx_source_compiles([=[
        #include <sycl/sycl.hpp>
        int main() {
            sycl::queue queue(sycl::gpu_selector_v);
            double* value = sycl::malloc_shared<double>(1, queue);
            queue.single_task([=] { *value = 1.0; }).wait_and_throw();
            sycl::free(value, queue);
        }
    ]=] FUNDEMGAMMA_SYCL_NVPTX_LINKS)
    if(NOT FUNDEMGAMMA_SYCL_NVPTX_LINKS)
        message(FATAL_ERROR "DPC++ must compile and link SYCL for ${sycl_target} with the selected CUDA toolkit.")
    endif()
    file(GLOB_RECURSE sycl_sources CONFIGURE_DEPENDS "${sphinxsys_source}/src/src_sycl/shared/*.cpp")
    file(GLOB_RECURSE sycl_headers CONFIGURE_DEPENDS
        "${sphinxsys_source}/src/src_sycl/shared/*.h" "${sphinxsys_source}/src/src_sycl/shared/*.hpp")
    foreach(header IN LISTS sycl_headers)
        get_filename_component(directory "${header}" DIRECTORY)
        list(APPEND sycl_includes "${directory}")
    endforeach()
    list(REMOVE_DUPLICATES sycl_includes)
    target_sources(sphinxsys_3d PRIVATE ${sycl_sources})
    target_include_directories(sphinxsys_3d PUBLIC ${sycl_includes})
    target_include_directories(simbody_system_3d PRIVATE ${sycl_includes})
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(simbody_system_3d PRIVATE -ffp-model=precise -fno-fast-math)
    endif()
    get_target_property(definitions sphinxsys_lib INTERFACE_COMPILE_DEFINITIONS)
    list(FILTER definitions EXCLUDE REGEX "^SPHINXSYS_USE_SYCL=")
    set_property(TARGET sphinxsys_lib PROPERTY INTERFACE_COMPILE_DEFINITIONS ${definitions} SPHINXSYS_USE_SYCL=1)
    target_link_libraries(sphinxsys_lib INTERFACE oneDPL)
    target_compile_options(sphinxsys_lib INTERFACE ${sycl_flags} ${sycl_compile_flags})
endfunction()

function(fundemgamma_import_sycl_backend)
    set(build "${FUNDEMGAMMA_SPHINXSYS_BUILD_DIR}")
    set(archive "${build}/upstream/src/libsphinxsys_3d.a")
    set(database "${build}/compile_commands.json")
    foreach(path IN ITEMS "${archive}" "${database}" "${build}/CMakeCache.txt")
        if(NOT EXISTS "${path}")
            message(FATAL_ERROR "Missing SPHinXsys SYCL build file: ${path}. Configure and build sph/ with DPC++ first.")
        endif()
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
    endforeach()
    load_cache("${build}" READ_WITH_PREFIX sph_ SPHinXsys_SOURCE_DIR CMAKE_CXX_COMPILER)
    file(REAL_PATH "${sph_SPHinXsys_SOURCE_DIR}" source)
    if(NOT source STREQUAL sphinxsys_source OR NOT EXISTS "${sph_CMAKE_CXX_COMPILER}")
        message(FATAL_ERROR "The SPHinXsys SYCL archive needs the pinned source directory and its original DPC++ compiler.")
    endif()

    # Match the actual 3D compile definitions and header paths, including Eigen and
    # oneDPL. Upstream changes precision in local scope, so its cache alone is insufficient.
    file(STRINGS "${database}" command LIMIT_COUNT 1 REGEX "\"command\".*CMakeFiles/sphinxsys_3d.dir/")
    if(NOT command)
        message(FATAL_ERROR "No SPHinXsys 3D compile command found in ${database}.")
    endif()
    string(REGEX REPLACE ",$" "" command "${command}")
    string(JSON command GET "{${command}}" command)
    separate_arguments(flags UNIX_COMMAND "${command}")
    foreach(flag IN ITEMS -DSPH_NDIM=3 -DSPHINXSYS_USE_FLOAT=0 -DSPHINXSYS_USE_ONEDPL=1
            -DSPHINXSYS_USE_SYCL=1 "-fsycl-targets=${sycl_target}" "--cuda-gpu-arch=sm_${CMAKE_CUDA_ARCHITECTURES}")
        if(NOT flag IN_LIST flags)
            message(FATAL_ERROR "Incompatible SPHinXsys SYCL archive, expected ${flag} in ${database}.")
        endif()
    endforeach()
    execute_process(COMMAND "${CMAKE_NM}" -C --extern-only --defined-only "${archive}"
        OUTPUT_VARIABLE symbols COMMAND_ERROR_IS_FATAL ANY)
    if(NOT symbols MATCHES " T SPH::SPHAdaptation::SPHAdaptation[(]double, double, double[)]"
       OR NOT symbols MATCHES " T SPH::RadixSort::sort[(]SPH::execution::DeviceExecution")
        message(FATAL_ERROR "Expected 3D FP64 and SYCL symbols in ${archive}.")
    endif()
    set(headers)
    set(previous "")
    foreach(arg IN LISTS flags)
        if(arg MATCHES "^(-D|-I|-isystem)" OR previous STREQUAL "-isystem")
            list(APPEND headers "${arg}")
        endif()
        set(previous "${arg}")
    endforeach()

    set(dpc "${sph_CMAKE_CXX_COMPILER}")
    execute_process(COMMAND "${dpc}" -print-file-name=libsycl.so
        OUTPUT_VARIABLE runtime OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    if(NOT EXISTS "${runtime}")
        message(FATAL_ERROR "No SYCL runtime found for ${dpc}.")
    endif()
    add_library(FunDEMGamma_prebuiltSphinxsys STATIC IMPORTED)
    set_target_properties(FunDEMGamma_prebuiltSphinxsys PROPERTIES IMPORTED_LOCATION "${archive}")
    target_link_libraries(FunDEMGamma_prebuiltSphinxsys INTERFACE sphinxsys_core "${runtime}")
    set(sphinxsys_library FunDEMGamma_prebuiltSphinxsys PARENT_SCOPE)

    set(base "${CMAKE_CURRENT_BINARY_DIR}/SPHBackend")
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/SPHBackend.cpp")
    set(compile_flags -std=c++17 -fPIC -O3 -fno-fast-math -ffp-contract=off ${sycl_flags})
    add_custom_command(OUTPUT "${base}.host.o"
        COMMAND "${dpc}" ${compile_flags} ${sycl_compile_flags} ${headers}
            "-I${PROJECT_SOURCE_DIR}" "-I${FUNDEMGAMMA_SOURCE_DIR}"
            "-I${CUDAToolkit_INCLUDE_DIRS}" "-I${CUDAToolkit_INCLUDE_DIRS}/cccl"
            -DFUNDEMGAMMA_HAS_CUDA=1 -DFUNDEMGAMMA_SPH_HAS_GPU=1
            -MD -MF "${base}.d" -c "${src}" -o "${base}.host.o"
        DEPENDS "${src}" "${database}" "${dpc}" DEPFILE "${base}.d" VERBATIM)
    # Keep registration constructors with the host code so the static linker
    # cannot discard the device image as an unreferenced archive member.
    add_custom_command(OUTPUT "${base}.o"
        # The native oneDPL sort kernels are first launched at an advection sort interval.
        # Device linking cannot infer that dependency from the host RadixSort symbol.
        COMMAND "${dpc}" ${compile_flags} -fsycl-link "${base}.host.o"
            -Wl,--whole-archive "${archive}" -Wl,--no-whole-archive -o "${base}.image.o"
        COMMAND "${CMAKE_LINKER}" -r "${base}.host.o" "${base}.image.o" -o "${base}.o"
        BYPRODUCTS "${base}.image.o" DEPENDS "${base}.host.o" "${archive}" VERBATIM)
    set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES "${base}.d")
    add_custom_target(FunDEMGamma_sphBackend DEPENDS "${base}.o")
    set(sph_backend "${base}.o" PARENT_SCOPE)
endfunction()
