# F16 ticket 38a: the guide capture (portable doctests, the Metal syntax check of the kernel and the backend's Python test; no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests and PYTHON3_EXECUTABLE exist.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_guide_capture.cpp)

# The capture kernel, warnings are errors (the metallib itself is built without -Werror).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_38a_msl_guide_capture
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/shaders/guide_capture.metal)
    set_tests_properties(f16_38a_msl_guide_capture PROPERTIES LABELS "f16;38a" TIMEOUT 300)
endif()
