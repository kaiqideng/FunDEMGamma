find_package(CCCL CONFIG REQUIRED COMPONENTS libcudacxx HINTS "${CUDAToolkit_LIBRARY_DIR}/cmake/cccl")

add_library(
    FunDEMGamma_geometry STATIC
    storage/GeometryStorage.cpp
    types/GeometryInput.cpp
    types/LevelSetGeometry.cpp
    types/SignedDistance.cpp
    types/SurfaceNode.cpp
    types/SurfaceTriangle.cpp
    types/myLevelsetGeometry.cpp
)
add_library(FunDEMGamma::geometry ALIAS FunDEMGamma_geometry)

target_sources(
    FunDEMGamma_geometry
    PUBLIC
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${FUNDEMGAMMA_SOURCE_DIR}"
        FILES
            storage/GeometryStorage.h
            types/GeometryInput.h
            types/LevelSetGeometry.h
            types/SignedDistance.h
            types/SurfaceNode.h
            types/SurfaceTriangle.h
            types/myLevelsetGeometry.h
)

target_link_libraries(
    FunDEMGamma_geometry
    PUBLIC
        FunDEMGamma::data
        CCCL::libcudacxx
        FunDEMGamma::math
)

if(FUNDEMGAMMA_ENABLE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(FunDEMGamma_geometry PRIVATE OpenMP::OpenMP_CXX)
endif()
