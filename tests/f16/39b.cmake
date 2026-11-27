# F16 ticket 39, runner side (brief 39b): the Python test of the textured decal reference (tools/f16_reference.py), of the DEC-5 backend
# (tools/f16_decal_texture.py) and of the key module tools/f16_keys/39.py; no GPU (a fake renderer script in a temporary folder).  Included by
# the glob at the end of tests/CMakeLists.txt, after UV_EXECUTABLE and F15_PYTHON_PROBE_RESULT exist.
#
# The test needs numpy: exactly the command line of tests/f16/38c1.cmake (uv with the offline mitsuba + numpy cache, which the probe
# guarantees; neither test nor tool imports Mitsuba).
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_decal_texture_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_decal_texture.py)
    set_tests_properties(f16_decal_texture_python PROPERTIES LABELS "f16;39;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 39 Python test (f16_decal_texture_python) skipped: uv with an offline mitsuba + "
                   "numpy cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
