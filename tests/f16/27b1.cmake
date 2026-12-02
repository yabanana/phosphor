# F16 ticket 27b (brief 27b1): the Python tests of the runner side of ticket 27b -- the key module tools/f16_keys/27b.py (the exit rigs' keys
# and their four kinds), the backend of the two script keys (tools/f16_raster_toggle_check.py) and the exit classes of the reference tool
# (tools/f16_raster_reference.py).  Numpy Python tests, no GPU process.  Included by the glob at the end of tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_27b_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_27b.py)
    set_tests_properties(f16_keys_27b_python PROPERTIES LABELS "f16;27b1;python" TIMEOUT 300)
    add_test(NAME f16_raster_toggle_check_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_raster_toggle_check.py)
    set_tests_properties(f16_raster_toggle_check_python PROPERTIES LABELS "f16;27b1;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 27b1 Python tests (f16_keys_27b_python, f16_raster_toggle_check_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
