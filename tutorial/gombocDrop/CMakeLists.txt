if(TARGET FunDEMGamma::output)
    add_executable(gombocDrop gombocDrop.cpp)
    target_link_libraries(gombocDrop PRIVATE FunDEMGamma::FunDEMGamma FunDEMGamma::output)
    file(GENERATE
        OUTPUT "$<TARGET_FILE_DIR:gombocDrop>/Gomboc.obj"
        INPUT "${CMAKE_CURRENT_SOURCE_DIR}/Gomboc.obj"
    )
endif()
