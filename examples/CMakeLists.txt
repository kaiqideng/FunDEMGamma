add_executable(scaleRadii EXCLUDE_FROM_ALL field-layout/scaleRadii.cu)
target_link_libraries(scaleRadii PRIVATE FunDEMGamma::FunDEMGamma)
