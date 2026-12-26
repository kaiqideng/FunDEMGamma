# Keep DPC++ isolated from the application's MSVC/GCC and NVCC toolchain.
if(NOT (WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
    message(FATAL_ERROR "SPH GPU requires Windows or Linux (including WSL).")
endif()
get_filename_component(cuda_root "${CUDAToolkit_BIN_DIR}" DIRECTORY)
set(sycl_target nvptx64-nvidia-cuda)
set(sycl_flags -fsycl "-fsycl-targets=${sycl_target}" "--cuda-path=${cuda_root}" -Wno-unknown-cuda-version)
set(sycl_compile_flags -include oneapi/dpl/numeric)
if(WIN32)
    list(APPEND sycl_flags -fms-runtime-lib=dll)
    list(APPEND sycl_compile_flags -Wno-ignored-attributes -Wno-null-dereference)
else()
    list(APPEND sycl_compile_flags -Xarch_device -mlong-double-64)
endif()

# DPC++ embeds PTX for newer GPUs. Select the lowest requested compute
# capability so a portable CUDA build also runs the fluid kernels on that GPU.
set(sycl_architecture "")
foreach(architecture IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(NOT architecture MATCHES "^([0-9]+)(-real|-virtual)?$")
        message(FATAL_ERROR "Set CMAKE_CUDA_ARCHITECTURES to one or more numeric CUDA architectures for SPH GPU.")
    endif()
    if(NOT sycl_architecture OR CMAKE_MATCH_1 LESS sycl_architecture)
        set(sycl_architecture "${CMAKE_MATCH_1}")
    endif()
endforeach()
if(NOT sycl_architecture)
    message(FATAL_ERROR "Set CMAKE_CUDA_ARCHITECTURES for the SYCL archive and the DEM build.")
endif()
list(APPEND sycl_flags "-Xsycl-target-backend=${sycl_target}" "--cuda-gpu-arch=sm_${sycl_architecture}")

function(fundemgamma_build_sycl_archive)
    # The pinned upstream's SYCL switch forces float and rejects open-source DPC++.
    # Add its native device sources and flags to its FP64 3D target instead.
    if(WIN32)
        # The pinned upstream sets cl.exe switches even for the clang++ driver.
        get_property(core_flags TARGET sphinxsys_core PROPERTY INTERFACE_COMPILE_OPTIONS)
        list(REMOVE_ITEM core_flags /EHsc /MP /permissive- /bigobj)
        set_property(TARGET sphinxsys_core PROPERTY INTERFACE_COMPILE_OPTIONS "${core_flags}")
        # Simbody's Windows import library omits inline mass-property templates.
        # Compile those inline bodies locally, keeping its other DLL imports intact.
        set_property(SOURCE
            "${sphinxsys_source}/src/simbody_system/simbody_system.cpp"
            "${sphinxsys_source}/src/shared/simbody_sphinxsys/body_part_for_simbody.cpp"
            TARGET_DIRECTORY sphinxsys_3d APPEND PROPERTY COMPILE_OPTIONS -Xclang -fno-dllexport-inlines)
        find_path(FUNDEMGAMMA_ONEDPL_INCLUDE_DIR oneapi/dpl/algorithm REQUIRED)
        target_include_directories(sphinxsys_lib SYSTEM INTERFACE "${FUNDEMGAMMA_ONEDPL_INCLUDE_DIR}")
    else()
        find_package(oneDPL CONFIG REQUIRED)
        target_link_libraries(sphinxsys_lib INTERFACE oneDPL)
    endif()
    include(CheckCXXSourceCompiles)
    set(CMAKE_TRY_COMPILE_CONFIGURATION Release)
    string(JOIN " " CMAKE_REQUIRED_FLAGS ${sycl_flags})
    string(REPLACE "--cuda-path=${cuda_root}" "\"--cuda-path=${cuda_root}\"" CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS}")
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

    target_compile_options(sphinxsys_lib INTERFACE ${sycl_flags} ${sycl_compile_flags})
    if(WIN32)
        # Pass every device object to DPC++, including the sort kernels instantiated
        # outside SPHBackend.cpp. A response file avoids the Windows command length limit.
        file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/sphinxsys-objects.rsp"
            CONTENT "\"$<JOIN:$<TARGET_OBJECTS:sphinxsys_3d>,\"\n\">\"\n")
    endif()
endfunction()

function(fundemgamma_import_sycl_backend)
    set(build "${FUNDEMGAMMA_SPHINXSYS_BUILD_DIR}")
    set(archive "${build}/upstream/src/${CMAKE_STATIC_LIBRARY_PREFIX}sphinxsys_3d${CMAKE_STATIC_LIBRARY_SUFFIX}")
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
    file(STRINGS "${database}" command LIMIT_COUNT 1 REGEX "\"command\".*sphinxsys_3d[.]dir")
    if(NOT command)
        message(FATAL_ERROR "No SPHinXsys 3D compile command found in ${database}.")
    endif()
    string(REGEX REPLACE ",$" "" command "${command}")
    string(JSON command GET "{${command}}" command)
    separate_arguments(flags NATIVE_COMMAND "${command}")
    foreach(flag IN ITEMS -DSPH_NDIM=3 -DSPHINXSYS_USE_FLOAT=0 -DSPHINXSYS_USE_ONEDPL=1
            -DSPHINXSYS_USE_SYCL=1 "-fsycl-targets=${sycl_target}" "--cuda-gpu-arch=sm_${sycl_architecture}")
        if(NOT flag IN_LIST flags)
            message(FATAL_ERROR "Incompatible SPHinXsys SYCL archive, expected ${flag} in ${database}.")
        endif()
    endforeach()
    set(headers)
    set(previous "")
    foreach(arg IN LISTS flags)
        if(arg MATCHES "^(-D|-I|-isystem)" OR previous STREQUAL "-isystem")
            list(APPEND headers "${arg}")
        endif()
        set(previous "${arg}")
    endforeach()

    set(dpc "${sph_CMAKE_CXX_COMPILER}")
    set(base "${CMAKE_CURRENT_BINARY_DIR}/SPHBackend")
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/SPHBackend.cpp")
    set(compile_flags -std=c++17 -O3 -fno-fast-math -ffp-contract=off ${sycl_flags})
    add_library(FunDEMGamma_prebuiltSphinxsys STATIC IMPORTED)
    set_target_properties(FunDEMGamma_prebuiltSphinxsys PROPERTIES IMPORTED_LOCATION "${archive}")
    target_link_libraries(FunDEMGamma_prebuiltSphinxsys INTERFACE sphinxsys_core)
    set(sphinxsys_library FunDEMGamma_prebuiltSphinxsys PARENT_SCOPE)

    if(WIN32)
        set(objects "${build}/sphinxsys-objects.rsp")
        if(NOT EXISTS "${objects}")
            message(FATAL_ERROR "Reconfigure sph/ with the Windows DPC++ toolchain to generate ${objects}.")
        endif()
        # The DPC++ objects name the matching SYCL import libraries with /DEFAULTLIB.
        get_filename_component(dpc_bin "${dpc}" DIRECTORY)
        target_link_directories(FunDEMGamma_prebuiltSphinxsys INTERFACE "${dpc_bin}/../lib")
        target_link_options(FunDEMGamma_prebuiltSphinxsys INTERFACE "$<HOST_LINK:/NODEFAULTLIB:LIBCMT>")
        string(JOIN "\"\n\"" includes ${headers})
        set(header_response "${base}.rsp")
        file(GENERATE OUTPUT "${header_response}" CONTENT "\"${includes}\"\n")
        set(headers "@${header_response}")
        set(host "${base}.host.obj")
    else()
        execute_process(COMMAND "${CMAKE_NM}" -C --extern-only --defined-only "${archive}"
            OUTPUT_VARIABLE symbols COMMAND_ERROR_IS_FATAL ANY)
        if(NOT symbols MATCHES " T SPH::SPHAdaptation::SPHAdaptation[(]double, double, double[)]"
           OR NOT symbols MATCHES " T SPH::RadixSort::sort[(]SPH::execution::DeviceExecution")
            message(FATAL_ERROR "Expected 3D FP64 and SYCL symbols in ${archive}.")
        endif()
        execute_process(COMMAND "${dpc}" -print-file-name=libsycl.so
            OUTPUT_VARIABLE runtime OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
        if(NOT EXISTS "${runtime}")
            message(FATAL_ERROR "No SYCL runtime found for ${dpc}.")
        endif()
        target_link_libraries(FunDEMGamma_prebuiltSphinxsys INTERFACE "${runtime}")
        list(APPEND compile_flags -fPIC)
        set(host "${base}.host.o")
    endif()

    set(cuda_includes ${CUDAToolkit_INCLUDE_DIRS})
    foreach(directory IN LISTS CUDAToolkit_INCLUDE_DIRS)
        if(IS_DIRECTORY "${directory}/cccl")
            list(APPEND cuda_includes "${directory}/cccl")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES cuda_includes)
    list(TRANSFORM cuda_includes PREPEND "-I")
    # Keep the backend a single DPC++ translation unit. Track its private headers on both generators.
    set(backend_headers
        backend/checkpoint.h
        backend/GpuAcousticStep.h
        backend/JetInlet.h
        backend/nativeParticles.h
        backend/WallParticleGroup.h)
    add_custom_command(OUTPUT "${host}"
        COMMAND "${dpc}" ${compile_flags} ${sycl_compile_flags} ${headers}
            "-I${PROJECT_SOURCE_DIR}" "-I${FUNDEMGAMMA_SOURCE_DIR}" ${cuda_includes}
            -DFUNDEMGAMMA_HAS_CUDA=1 -DFUNDEMGAMMA_SPH_HAS_GPU=1
            -MD -MF "${base}.d" -c "${src}" -o "${host}"
        DEPENDS "${src}" ${backend_headers} "${database}" "${dpc}" ${header_response} DEPFILE "${base}.d" VERBATIM)

    # The static linker must keep the SYCL image registration constructors.
    if(WIN32)
        add_custom_command(OUTPUT "${base}.image.obj"
            COMMAND "${dpc}" ${compile_flags} -fsycl-link "${host}" "@${objects}" -o "${base}.image.obj"
            DEPENDS "${host}" "${archive}" "${objects}" VERBATIM)
        add_custom_target(FunDEMGamma_sphBackend DEPENDS "${base}.image.obj")
        target_link_libraries(FunDEMGamma_prebuiltSphinxsys INTERFACE "${base}.image.obj")
        set(sph_backend "${host}" PARENT_SCOPE)
    else()
        add_custom_command(OUTPUT "${base}.o"
            COMMAND "${dpc}" ${compile_flags} -fsycl-link "${host}"
                -Wl,--whole-archive "${archive}" -Wl,--no-whole-archive -o "${base}.image.o"
            COMMAND "${CMAKE_LINKER}" -r "${host}" "${base}.image.o" -o "${base}.o"
            BYPRODUCTS "${base}.image.o" DEPENDS "${host}" "${archive}" VERBATIM)
        add_custom_target(FunDEMGamma_sphBackend DEPENDS "${base}.o")
        set(sph_backend "${base}.o" PARENT_SCOPE)
    endif()
    set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES "${base}.d")
endfunction()
