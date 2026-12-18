# F16 ticket 41, runner side (brief 41b): the Python test of the attached / ordered decal runner (tools/f16_decal_attach.py), of the
# reference it uses (tools/f16_reference.py) and of the key module tools/f16_keys/41.py; no GPU (a fake renderer script in a temporary
# folder).  Included by the glob at the end of tests/CMakeLists.txt, after UV_EXECUTABLE and F15_PYTHON_PROBE_RESULT exist.
#
# The test needs numpy: exactly the command line of tests/f16/38c1.cmake (uv with the offline mitsuba + numpy cache, which the probe
# guarantees; neither test nor tool imports Mitsuba).
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_decal_attach_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_decal_attach.py)
    set_tests_properties(f16_decal_attach_python PROPERTIES LABELS "f16;41;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 41 Python test (f16_decal_attach_python) skipped: uv with an offline mitsuba + "
                   "numpy cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
