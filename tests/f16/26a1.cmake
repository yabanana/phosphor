# F16 ticket 26 (brief 26a1): the Python test of tools/f16_keys/26.py (the variant, identity, overlap and M1 keys of raster transport) and
# tools/f16_raster_layers.py (the layer helpers).  Numpy Python test, no GPU process.  Included by the glob at the end of tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_26_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_26.py)
    set_tests_properties(f16_keys_26_python PROPERTIES LABELS "f16;26;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 26 Python test (f16_keys_26_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
