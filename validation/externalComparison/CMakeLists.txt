include(LammpsCaseSources.cmake)
add_executable(
    externalComparison EXCLUDE_FROM_ALL
    Comparison.cpp
    LammpsCases.cpp
    PfcCases.cpp
    ${LAMMPS_CASE_SOURCES}
    cases/pfc-linear-restitution-md0-beta02/pfc-linear-restitution-md0-beta02.cpp
    cases/pfc-linear-restitution-md0-beta06/pfc-linear-restitution-md0-beta06.cpp
    cases/pfc-linear-restitution-md0-sweep/pfc-linear-restitution-md0-sweep.cpp
)
target_include_directories(externalComparison PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(externalComparison PRIVATE FunDEMGamma::FunDEMGamma)
