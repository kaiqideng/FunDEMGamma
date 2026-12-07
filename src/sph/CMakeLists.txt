add_library(
    FunDEMGamma_sph STATIC
    ../execution/cpu/SPHNeighborhood.cpp
    ../particle/storage/SPHParticleStorage.cpp
    ../particle/types/SPHParameters.cpp
    ../particle/types/SPHParticle.cpp
    ../solver/SPHSolverCpu.cpp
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
            ../execution/sharedCore/SPHAcousticPair.h
            ../execution/sharedCore/sphFluidFunction.h
            ../particle/storage/SPHParticleStorage.h
            ../particle/types/SPHParameters.h
            ../particle/types/SPHParticle.h
            ../solver/SPHSolverCpu.h
)

target_link_libraries(
    FunDEMGamma_sph
    PUBLIC
        FunDEMGamma::data
        FunDEMGamma::math
        FunDEMGamma::particle
)
