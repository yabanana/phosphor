# F16 ticket 25b: the Python test of tools/f16_keys/25b.py (the raster-transport keys) and tools/f16_raster_compare.py (the metric).
# Numpy Python test, no GPU process.  Included by the glob at the end of tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_25b_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_25b.py)
    set_tests_properties(f16_keys_25b_python PROPERTIES LABELS "f16;25b;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 25b Python test (f16_keys_25b_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
