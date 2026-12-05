if(TARGET FunDEMGamma::output)
    add_executable(bondCantilever EXCLUDE_FROM_ALL bondCantilever.cpp)
    target_link_libraries(bondCantilever PRIVATE FunDEMGamma::FunDEMGamma FunDEMGamma::output)
endif()
