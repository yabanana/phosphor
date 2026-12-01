# F16 ticket 17, runner side (brief 17b): the Python test of tools/f16_keys/17.py (the FOG-1 / FOG-2 keys and the fog-pane-400 report) and of
# the fog closed forms of tools/f16_reference.py.  Numpy Python test, no GPU process.  Included by the glob at the end of tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_17_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_17.py)
    set_tests_properties(f16_keys_17_python PROPERTIES LABELS "f16;17b;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 17b Python test (f16_keys_17_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
