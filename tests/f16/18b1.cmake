# F16 ticket 18b, runner side (brief 18b1): the Python test of tools/f16_keys/18b.py (the SHD-2 keys and the acceptance keys of the CSM
# rules of blended casters).  Numpy / Mitsuba Python test, no GPU process.  Included by the glob at the end of tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_18b_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_18b.py)
    set_tests_properties(f16_keys_18b_python PROPERTIES LABELS "f16;18b1;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 18b1 Python test (f16_keys_18b_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
