# F16 ticket 38c, runner side (brief 38c1): the Python test of the DEC-6 backend (tools/f16_decal_overflow.py) and of the key module
# tools/f16_keys/38c.py; no GPU (a fake renderer script in a temporary folder).  Included by the glob at the end of tests/CMakeLists.txt,
# after UV_EXECUTABLE and F15_PYTHON_PROBE_RESULT exist.
#
# The test needs numpy: exactly the command line of tests/f16/38b3.cmake (uv with the offline mitsuba + numpy cache, which the probe
# guarantees; neither test nor tool imports Mitsuba).
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_decal_overflow_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_decal_overflow.py)
    set_tests_properties(f16_decal_overflow_python PROPERTIES LABELS "f16;38c;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 38c Python test (f16_decal_overflow_python) skipped: uv with an offline mitsuba + "
                   "numpy cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
