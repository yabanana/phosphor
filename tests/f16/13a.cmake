# F16 ticket 13a: indexed overflow, part a -- portable doctests and the Metal syntax check of the skip vertex stages, no GPU.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_overflow_skip.cpp)

# The module type-checks with -Wall -Werror against the generated variants header (08.cmake is the pattern).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_13a_msl_overflow_skip
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/forward_overflow_skip.metal)
    set_tests_properties(f16_13a_msl_overflow_skip PROPERTIES LABELS "f16;13a" TIMEOUT 300)
endif()
