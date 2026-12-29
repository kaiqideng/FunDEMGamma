add_library(FunDEMGamma_data INTERFACE)
add_library(FunDEMGamma::data ALIAS FunDEMGamma_data)

target_sources(
    FunDEMGamma_data
    INTERFACE
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES
            AnimationLayout.h
            AnimationOutput.h
            CudaStatus.h
            DeviceLayout.h
            HostDeviceStorage.h
            ParaViewOutput.h
)

target_compile_features(FunDEMGamma_data INTERFACE cxx_std_17)

target_link_libraries(FunDEMGamma_data INTERFACE FunDEMGamma::math)

if(FUNDEMGAMMA_ENABLE_CUDA)
    target_link_libraries(FunDEMGamma_data INTERFACE CUDA::cudart)
endif()

if(WIN32 AND NOT FUNDEMGAMMA_HDF5_LIBRARY AND NOT FUNDEMGAMMA_HDF5_INCLUDE_DIR)
    # The Windows import target carries H5_BUILT_AS_DYNAMIC_LIB for HDF5 data symbols.
    find_package(hdf5 CONFIG QUIET COMPONENTS C shared)
    if(TARGET hdf5-shared)
        set(FUNDEMGAMMA_HDF5_LIBRARY hdf5-shared)
        get_target_property(FUNDEMGAMMA_HDF5_INCLUDE_DIR hdf5-shared INTERFACE_INCLUDE_DIRECTORIES)
    endif()
endif()
find_path(FUNDEMGAMMA_HDF5_INCLUDE_DIR NAMES hdf5.h PATH_SUFFIXES hdf5/serial)
find_library(FUNDEMGAMMA_HDF5_LIBRARY NAMES hdf5 hdf5_serial)

if(FUNDEMGAMMA_HDF5_INCLUDE_DIR AND FUNDEMGAMMA_HDF5_LIBRARY)
    add_library(FunDEMGamma_output STATIC AnimationOutput.cpp FastStart.cpp ParaViewOutput.cpp)
    add_library(FunDEMGamma::output ALIAS FunDEMGamma_output)
    target_sources(
        FunDEMGamma_output
        PUBLIC
            FILE_SET public_headers
            TYPE HEADERS
            BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
            FILES FastStart.h Hdf5IO.h
    )
    target_compile_definitions(FunDEMGamma_output PUBLIC FUNDEMGAMMA_HAS_HDF5=1)
    target_include_directories(FunDEMGamma_output SYSTEM PUBLIC "${FUNDEMGAMMA_HDF5_INCLUDE_DIR}")
    target_link_libraries(
        FunDEMGamma_output
        PUBLIC
            FunDEMGamma::geometry
            FunDEMGamma::interaction
            FunDEMGamma::material
            FunDEMGamma::particle
            "${FUNDEMGAMMA_HDF5_LIBRARY}"
    )
endif()
