# F16 ticket 12: the counted 4 M triangle cap of the Transparency pass (decision 03), the debug burst pipeline (--debug-oit-burst) and the
# oit-partial-render rig.  Portable doctests and source scans, no GPU, plus the Metal syntax check of the burst module.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_partial_render.cpp)

# The burst module type-checks with -Wall -Werror against the generated variants header (11's f16_11_msl_transparent_order and 09b's
# f16_09b_msl_transparency_draw check the other two shaders of ticket 12).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_12_msl_transparency_burst
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/transparency_burst.metal)
    set_tests_properties(f16_12_msl_transparency_burst PROPERTIES LABELS "f16;12" TIMEOUT 300)
endif()
