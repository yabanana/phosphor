# F16 ticket 09a: the Transparency pass core -- portable doctests and the Metal syntax check of the new shader file, no GPU.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_transparency_pass.cpp)

# The new shader file type-checks with -Wall -Werror (it includes no generated header).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_09a_msl_transparency
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                     ${CMAKE_SOURCE_DIR}/shaders/transparency.metal)
    set_tests_properties(f16_09a_msl_transparency PROPERTIES LABELS "f16;09a" TIMEOUT 300)
endif()
