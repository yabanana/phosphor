# F16 ticket 12, runner side (brief 12b): the Python test of tools/f16_keys/12.py (PR-1 and the acceptance keys of the partial-render
# fixture at the 4 M-triangle cap).  Numpy Python test, no GPU process.  Included by the glob at the end of tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_12_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_12.py)
    set_tests_properties(f16_keys_12_python PROPERTIES LABELS "f16;12b;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 12b Python test (f16_keys_12_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
