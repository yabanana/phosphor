# F16 ticket 15b: the CSM pair of the lit Transparency fragment (the hard cascade lookup per transparent fragment).  Portable doctests and
# source scans (tests/test_transparency_lit_csm.cpp) and the Metal syntax check of the new module, no GPU.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_transparency_lit_csm.cpp)

# The CSM module (with shaders/shadow_csm_lookup.h) as one translation unit, warnings are errors (transparency_shading.h silences
# only material_shading.h's unused static helpers); both builds generate the variants header (add_dependencies(phosphor_core phosphor_variants),
# CMakeLists.txt).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_15b_msl_transparency_lit_csm
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/transparency_lit_csm.metal)
    set_tests_properties(f16_15b_msl_transparency_lit_csm PROPERTIES LABELS "f16;15b" TIMEOUT 300)
endif()
