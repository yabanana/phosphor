# F16 ticket 18a, runner side (brief 18a1): the Python tests of tools/f16_blend_ray.py (the backend of the SHD-1 / SHD-3 keys and the
# acceptance keys) and of tools/f16_keys/18a.py.  Numpy / Mitsuba Python tests, no GPU process.  Included by the glob at the end of
# tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_blend_ray_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_blend_ray.py)
    set_tests_properties(f16_blend_ray_python PROPERTIES LABELS "f16;18a1;python" TIMEOUT 300)
    add_test(NAME f16_keys_18a_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_18a.py)
    set_tests_properties(f16_keys_18a_python PROPERTIES LABELS "f16;18a1;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 18a1 Python tests (f16_blend_ray_python, f16_keys_18a_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
