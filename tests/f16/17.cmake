# F16 ticket 17: fog on transparent fragments.  Portable doctests, the --export-fog file writer and source scans
# (tests/test_transparency_fog.cpp), no GPU; the four lit modules and the composite keep their Metal syntax checks (14a, 14b, 15a,
# 15b, 09a); fog.metal (now including shaders/fog_lookup.h) gets one here.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_transparency_fog.cpp)

# fog.metal as one translation unit; -Wno-unused-function only for the included static helpers fog.metal never calls (the seven
# warnings, atmosphere_common.h's and texture_transform_core.h's, exist at the base: the metallib build uses -Wall without -Werror).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_17_msl_fog
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -Wno-unused-function -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/fog.metal)
    set_tests_properties(f16_17_msl_fog PROPERTIES LABELS "f16;17" TIMEOUT 300)
endif()
