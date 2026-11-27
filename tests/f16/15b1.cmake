# F16 ticket 15b, runner side (brief 15b1): the Python test of tools/f16_keys/15b.py (the LIT-2 @csm key `lit-shadow@csm` and its captures).
# Numpy Python test, no GPU process.  Included by the glob at the end of tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_15b_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_15b.py)
    set_tests_properties(f16_keys_15b_python PROPERTIES LABELS "f16;15b1;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 15b1 Python test (f16_keys_15b_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
