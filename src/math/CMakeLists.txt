add_library(FunDEMGamma_math INTERFACE)
add_library(FunDEMGamma::math ALIAS FunDEMGamma_math)

target_sources(
    FunDEMGamma_math
    INTERFACE
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES
            Constants.h
            FixedArray.h
            Indexing.h
            Mat3.h
            Quaternion.h
            Vec3.h
)

target_compile_features(FunDEMGamma_math INTERFACE cxx_std_17)
target_compile_definitions(FunDEMGamma_math INTERFACE FUNDEMGAMMA_HAS_CUDA=$<BOOL:${FUNDEMGAMMA_ENABLE_CUDA}>)

if(FUNDEMGAMMA_ENABLE_CUDA)
    target_link_libraries(FunDEMGamma_math INTERFACE libcudacxx::libcudacxx)
endif()

# Shared numerical headers must use the same rounding in the library and its callers.
if(MSVC)
    set(gamma_host_fp_options /fp:strict)
else()
    set(gamma_host_fp_options -fno-fast-math -ffp-contract=off)
endif()
string(JOIN "," gamma_nvcc_host_fp_options ${gamma_host_fp_options})
target_compile_options(
    FunDEMGamma_math
    INTERFACE
        "$<$<COMPILE_LANGUAGE:CXX>:${gamma_host_fp_options}>"
        "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--fmad=false;-Xcompiler=${gamma_nvcc_host_fp_options}>"
        "$<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-fno-fast-math;-ffp-contract=off>"
)
