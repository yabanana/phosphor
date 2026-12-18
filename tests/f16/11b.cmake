# F16 ticket 11, runner side (brief 11b): the Python test of tools/f16_keys/11.py (OIT-5 generated-order key, its unsorted control and
# the order acceptance keys).  Numpy Python test, no GPU process.  Included by the glob at the end of tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_11_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_11.py)
    set_tests_properties(f16_keys_11_python PROPERTIES LABELS "f16;11b;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 11b Python test (f16_keys_11_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
