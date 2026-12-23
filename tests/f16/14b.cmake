# F16 ticket 14b: the COLOR_0 and texture-transform variants of the lit Transparency pipelines.  Portable doctests
# (tests/test_transparency_lit_vc.cpp) and the Metal syntax check of the _vc module, no GPU.  Included by the glob at the end of
# tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_transparency_lit_vc.cpp)

# The _vc module as one translation unit, warnings are errors (transparency_shading.h silences only material_shading.h's unused
# static helpers); both builds generate the variants header (add_dependencies(phosphor_core phosphor_variants), CMakeLists.txt).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_14b_msl_transparency_lit_vc
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/transparency_lit_vc.metal)
    set_tests_properties(f16_14b_msl_transparency_lit_vc PROPERTIES LABELS "f16;14b" TIMEOUT 300)
endif()
