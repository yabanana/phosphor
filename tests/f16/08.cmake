# F16 ticket 08: transparent candidate list -- portable doctests and the Metal syntax check of the new kernels, no GPU.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_transparent_candidates.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../test_transparent_list_check.cpp)

# The three kernels type-check with -Wall -Werror against the generated variants header (both builds generate it:
# add_dependencies(phosphor_core phosphor_variants), CMakeLists.txt).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_08_msl_transparent
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/meshlet_transparent.metal)
    set_tests_properties(f16_08_msl_transparent PROPERTIES LABELS "f16;08" TIMEOUT 300)
endif()
