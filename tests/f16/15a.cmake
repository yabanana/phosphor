# F16 ticket 15a: the RT pair of the lit Transparency fragment (one lite sun ray per transparent fragment).  Portable doctests and
# source scans (tests/test_transparency_lit_rt.cpp) and the Metal syntax check of the new module, no GPU.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_transparency_lit_rt.cpp)

# The RT module as one translation unit, warnings are errors (its own pragma silences only the unused static helpers of the headers
# it includes); both builds generate the variants header (add_dependencies(phosphor_core phosphor_variants), CMakeLists.txt).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_15a_msl_transparency_lit_rt
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/transparency_lit_rt.metal)
    set_tests_properties(f16_15a_msl_transparency_lit_rt PROPERTIES LABELS "f16;15a" TIMEOUT 300)
endif()
