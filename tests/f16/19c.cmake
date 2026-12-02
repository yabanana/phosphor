# F16 ticket 19, runner side (brief 19c): the Python test of tools/f16_keys/19c.py (the lit OVF-1 reruns on the rigs of 15b, 16 and 17 with
# 19's ovf-lit kind on synthetic captures, the capture lines in process, the battery's row-18 selectors).  Numpy Python test, no GPU
# process.  Included by the glob at the end of tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_19c_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_19c.py)
    set_tests_properties(f16_keys_19c_python PROPERTIES LABELS "f16;19c;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 19c Python test (f16_keys_19c_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
