add_library(FunDEMGamma_data INTERFACE)
add_library(FunDEMGamma::data ALIAS FunDEMGamma_data)

target_sources(
    FunDEMGamma_data
    INTERFACE
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES
            AnimationOutput.h
            CudaStatus.h
            DeviceLayout.h
            HostDeviceStorage.h
            ParaViewOutput.h
            StateOutput.h
)

target_compile_features(FunDEMGamma_data INTERFACE cxx_std_17)

target_link_libraries(FunDEMGamma_data INTERFACE FunDEMGamma::math)

if(FUNDEMGAMMA_ENABLE_CUDA)
    target_link_libraries(FunDEMGamma_data INTERFACE CUDA::cudart)
endif()

find_path(FUNDEMGAMMA_HDF5_INCLUDE_DIR NAMES hdf5.h PATH_SUFFIXES hdf5/serial)
find_library(FUNDEMGAMMA_HDF5_LIBRARY NAMES hdf5 hdf5_serial)

if(FUNDEMGAMMA_HDF5_INCLUDE_DIR AND FUNDEMGAMMA_HDF5_LIBRARY)
    add_library(FunDEMGamma_output INTERFACE)
    add_library(FunDEMGamma::output ALIAS FunDEMGamma_output)
    target_include_directories(FunDEMGamma_output SYSTEM INTERFACE "${FUNDEMGAMMA_HDF5_INCLUDE_DIR}")
    target_link_libraries(
        FunDEMGamma_output
        INTERFACE
            FunDEMGamma::geometry
            FunDEMGamma::interaction
            FunDEMGamma::material
            FunDEMGamma::particle
            "${FUNDEMGAMMA_HDF5_LIBRARY}"
    )
endif()
