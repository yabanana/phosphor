# F16 ticket 23: the opaque colour pyramid (portable doctests, Metal syntax checks of the shared maths and the two new kernels, and the
# Python test of the backend of the PYR-1 keys; no GPU).  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests
# exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_opaque_pyramid.cpp)

# The shared maths header in one MSL translation unit (never part of the metallib), warnings are errors.
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_23_msl_math
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_CURRENT_LIST_DIR}/msl/23_opaque_pyramid_math.metal)
    set_tests_properties(f16_23_msl_math PROPERTIES LABELS "f16;23" TIMEOUT 300)
    # The two kernels of ticket 23, warnings are errors (the metallib itself is built without -Werror).
    add_test(NAME f16_23_msl_pyramid
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_SOURCE_DIR}/shaders/opaque_pyramid.metal)
    set_tests_properties(f16_23_msl_pyramid PROPERTIES LABELS "f16;23" TIMEOUT 300)
    add_test(NAME f16_23_msl_capture
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_SOURCE_DIR}/shaders/linear_capture_level.metal)
    set_tests_properties(f16_23_msl_capture PROPERTIES LABELS "f16;23" TIMEOUT 300)
endif()
