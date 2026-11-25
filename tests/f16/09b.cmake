# F16 ticket 09b part A: portable doctests and the Metal syntax check of the transparent stream, no GPU.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_oit_rows.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../test_transparency_draw.cpp)

# The module type-checks with -Wall -Werror against the generated variants header (both builds generate it:
# add_dependencies(phosphor_core phosphor_variants), CMakeLists.txt).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_09b_msl_transparency_draw
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/transparency_draw.metal)
    set_tests_properties(f16_09b_msl_transparency_draw PROPERTIES LABELS "f16;09b" TIMEOUT 300)
endif()
