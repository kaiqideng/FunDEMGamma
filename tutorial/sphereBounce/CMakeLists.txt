if(TARGET FunDEMGamma::output)
    add_executable(sphereBounce EXCLUDE_FROM_ALL sphereBounce.cpp)
    target_link_libraries(sphereBounce PRIVATE FunDEMGamma::FunDEMGamma FunDEMGamma::output)
endif()
