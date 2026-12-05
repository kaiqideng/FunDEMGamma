if(TARGET FunDEMGamma::output)
    add_executable(gombocDrop EXCLUDE_FROM_ALL gombocDrop.cpp)
    target_link_libraries(gombocDrop PRIVATE FunDEMGamma::FunDEMGamma FunDEMGamma::output)
endif()
