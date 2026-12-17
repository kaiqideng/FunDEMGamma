if(TARGET FunDEMGamma::sphCoupling AND TARGET FunDEMGamma::output)
    add_executable(sphJet EXCLUDE_FROM_ALL sphJet.cpp)
    target_link_libraries(sphJet PRIVATE FunDEMGamma::sphCoupling)
endif()
