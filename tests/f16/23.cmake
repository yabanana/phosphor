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

# The backend of the PYR-1 keys, its numpy evaluator and the key module: exactly 04's uv command line and guard (UV_EXECUTABLE and
# F15_PYTHON_PROBE_RESULT exist when this file is included, see tests/f16/04.cmake).  The backend runs in process against a fake renderer
# script of a temporary folder (no GPU, no lock); one case runs the real CPU-only `uv` evaluator command.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_pyramid_check_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_pyramid_check.py)
    set_tests_properties(f16_pyramid_check_python PROPERTIES LABELS "f16;23;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 23 Python test (f16_pyramid_check_python) skipped: uv with an offline mitsuba + numpy cache is not "
                   "available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
