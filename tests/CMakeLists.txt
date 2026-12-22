function(fundemgamma_add_test source label)
    get_filename_component(test_name "${source}" NAME_WE)
    add_executable("${test_name}" "${source}")
    target_link_libraries("${test_name}" PRIVATE FunDEMGamma::FunDEMGamma)
    target_compile_options("${test_name}" PRIVATE -UNDEBUG)
    add_test(NAME "${test_name}" COMMAND "${test_name}")
    set_tests_properties("${test_name}" PROPERTIES LABELS "${label}")
endfunction()

foreach(test_source IN ITEMS
    data/storageCpu.cpp
    execution/bondFunctionsCpu.cpp
    execution/contactDetectionCpu.cpp
    execution/contactFunctionsCpu.cpp
    execution/contactSearchCpu.cpp
    execution/interactionForceAssemblyCpu.cpp
    execution/motionIntegrationCpu.cpp
    geometry/geometryCpu.cpp
    geometry/geometryStorageCpu.cpp
    interaction/bondCpu.cpp
    interaction/bondParticlePairBoundsCpu.cpp
    interaction/contactCpu.cpp
    interaction/contactHistoryCpu.cpp
    interaction/interactionStorageCpu.cpp
    interaction/neighborRangeCpu.cpp
    material/bondMaterialCpu.cpp
    material/contactMaterialCpu.cpp
    material/particleMaterialCpu.cpp
    math/mathCpu.cpp
    particle/particleCpu.cpp
    solver/DEMSolver.cpp
    spatialGrid/spatialGridCpu.cpp
)
    fundemgamma_add_test("${test_source}" CPU)
endforeach()

if(FUNDEMGAMMA_ENABLE_CUDA)
    foreach(test_source IN ITEMS
        data/storageGpu.cu
        execution/bondFractureThresholdGpu.cu
        execution/bondFunctionsGpu.cu
        execution/contactDetectionGpu.cu
        execution/contactFunctionsGpu.cu
        execution/contactSearchGpu.cu
        execution/interactionForceAssemblyGpu.cu
        execution/levelSetSearchBoundsGpu.cu
        execution/motionIntegrationGpu.cu
        geometry/geometryGpu.cu
        geometry/geometryStorageGpu.cu
        interaction/bondGpu.cu
        interaction/contactGpu.cu
        interaction/contactHistoryGpu.cu
        interaction/interactionStorageGpu.cu
        interaction/neighborRangeGpu.cu
        material/bondMaterialGpu.cu
        material/contactMaterialGpu.cu
        material/particleMaterialGpu.cu
        math/mathGpu.cu
        particle/particleGpu.cu
        spatialGrid/spatialGridGpu.cu
    )
        fundemgamma_add_test("${test_source}" GPU)
    endforeach()
endif()

add_executable(levelSetVerletEnvelope execution/levelSetVerletEnvelope.cpp)
target_link_libraries(levelSetVerletEnvelope PRIVATE FunDEMGamma::FunDEMGamma)
add_test(NAME levelSetVerletEnvelopeCpu COMMAND levelSetVerletEnvelope cpu)
set_tests_properties(levelSetVerletEnvelopeCpu PROPERTIES LABELS CPU)
if(FUNDEMGAMMA_ENABLE_CUDA)
    add_test(NAME levelSetVerletEnvelopeGpu COMMAND levelSetVerletEnvelope gpu)
    set_tests_properties(levelSetVerletEnvelopeGpu PROPERTIES LABELS GPU)
endif()

set_target_properties(DEMSolver PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)

foreach(test_name IN ITEMS periodicBoundary periodicContactHistory)
    add_executable("${test_name}" "solver/${test_name}.cpp")
    target_link_libraries("${test_name}" PRIVATE FunDEMGamma::FunDEMGamma)
    set_target_properties("${test_name}" PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
    target_compile_options("${test_name}" PRIVATE -UNDEBUG)
    add_test(NAME "${test_name}Cpu" COMMAND "${test_name}" cpu)
    set_tests_properties("${test_name}Cpu" PROPERTIES LABELS CPU)
    if(FUNDEMGAMMA_ENABLE_CUDA)
        add_test(NAME "${test_name}Gpu" COMMAND "${test_name}" gpu)
        add_test(NAME "${test_name}Hybrid" COMMAND "${test_name}" hybrid)
        set_tests_properties("${test_name}Gpu" "${test_name}Hybrid" PROPERTIES LABELS GPU)
    endif()
endforeach()

if(FUNDEMGAMMA_ENABLE_CUDA)
    fundemgamma_add_test(solver/gpuStepBatch.cu GPU)
    if(TARGET FunDEMGamma::output)
        target_compile_definitions(gpuStepBatch PRIVATE FUNDEMGAMMA_TEST_HAS_HDF5)
    endif()

    add_executable(contactSearchGrowth solver/contactSearchGrowth.cpp)
    target_link_libraries(contactSearchGrowth PRIVATE FunDEMGamma::FunDEMGamma)
    target_compile_options(contactSearchGrowth PRIVATE -UNDEBUG)
    add_test(NAME contactSearchGrowthGpu COMMAND contactSearchGrowth gpu)
    add_test(NAME contactSearchGrowthHybrid COMMAND contactSearchGrowth hybrid)
    set_tests_properties(contactSearchGrowthGpu contactSearchGrowthHybrid PROPERTIES LABELS GPU)

    add_test(NAME DEMSolverCouplingGpu COMMAND DEMSolver gpu coupling)
    add_test(NAME DEMSolverCouplingHybrid COMMAND DEMSolver hybrid coupling)
    set_tests_properties(DEMSolverCouplingGpu DEMSolverCouplingHybrid PROPERTIES LABELS GPU)
endif()

if(TARGET FunDEMGamma::output)
    target_link_libraries(DEMSolver PRIVATE FunDEMGamma::output)
    target_compile_definitions(DEMSolver PRIVATE FUNDEMGAMMA_TEST_HAS_HDF5)

    add_test(NAME DEMSolverOutputCpu COMMAND DEMSolver cpu)
    set_tests_properties(DEMSolverOutputCpu PROPERTIES LABELS CPU)
    if(FUNDEMGAMMA_ENABLE_CUDA)
        add_test(NAME DEMSolverOutputGpu COMMAND DEMSolver gpu)
        add_test(NAME DEMSolverOutputHybrid COMMAND DEMSolver hybrid)
        set_tests_properties(DEMSolverOutputGpu DEMSolverOutputHybrid PROPERTIES LABELS GPU)
    endif()
endif()

if(TARGET FunDEMGamma::sphCoupling)
    add_executable(nativeFluid sph/nativeFluid.cpp)
    add_executable(sphCoupling solver/sphCoupling.cpp)
    target_link_libraries(nativeFluid PRIVATE FunDEMGamma::sphCoupling)
    target_link_libraries(sphCoupling PRIVATE FunDEMGamma::sphCoupling)
    if(TARGET FunDEMGamma::output)
        target_link_libraries(sphCoupling PRIVATE FunDEMGamma::output)
        target_compile_definitions(sphCoupling PRIVATE FUNDEMGAMMA_TEST_HAS_HDF5)
    endif()

    add_test(NAME nativeFluid COMMAND nativeFluid)
    add_test(NAME sphCouplingCpu COMMAND sphCoupling)
    set_tests_properties(nativeFluid sphCouplingCpu PROPERTIES LABELS CPU)

    if(FUNDEMGAMMA_ENABLE_SPH_GPU)
        add_executable(sphCouplingGpu solver/sphCouplingGpu.cpp solver/sphWallMotionGpu.cu)
        set_target_properties(sphCouplingGpu PROPERTIES LINKER_LANGUAGE CXX)
        target_link_libraries(sphCouplingGpu PRIVATE FunDEMGamma::sphCoupling)
        if(TARGET FunDEMGamma::output)
            target_link_libraries(sphCouplingGpu PRIVATE FunDEMGamma::output)
            target_compile_definitions(sphCouplingGpu PRIVATE FUNDEMGAMMA_TEST_HAS_HDF5)
        endif()
        add_test(NAME sphCouplingGpu COMMAND sphCouplingGpu)
        set_tests_properties(sphCouplingGpu PROPERTIES LABELS GPU)
    endif()
endif()
