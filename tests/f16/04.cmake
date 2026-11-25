# F16 ticket 04: transparency validation bench, runner and skeletons (portable doctests and Python tests, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests, UV_EXECUTABLE, F15_PYTHON_PROBE_RESULT and
# PYTHON3_EXECUTABLE exist.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_f16_bench_options.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../test_transparency_validation.cpp)

# The numpy tests use exactly the command line of the F15 list (tests/CMakeLists.txt): uv with an offline mitsuba + numpy cache.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    foreach(f16_test f16_check f16_clip_check)
        add_test(NAME ${f16_test}_python
            COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                    python -I ${CMAKE_SOURCE_DIR}/tools/test_${f16_test}.py)
        set_tests_properties(${f16_test}_python PROPERTIES LABELS "f16;04;python" TIMEOUT 300)
    endforeach()
else()
    message(STATUS "F16 ticket 04 Python tests (f16_check_python, f16_clip_check_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()

# The activation script test is stdlib only (a fake phosphor in a temporary build directory).
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_activation_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_activation_check.py)
    set_tests_properties(f16_activation_check_python PROPERTIES LABELS "f16;04;python" TIMEOUT 300)
endif()
