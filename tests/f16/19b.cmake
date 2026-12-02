# F16 ticket 19, runner side (brief 19b): the Python test of tools/f16_keys/19.py (the cull-class keys, the OVF-1 reruns of the rigs of 14a,
# 14b and 15a, the six evaluation kinds on synthetic captures), of the reference's edge band (tools/f16_reference.py `edge_band`) and of
# the `--module` option of tools/f16_vc_assets.py (in-process, never started).  Numpy Python test, no GPU process.  Included by the glob at
# the end of tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_19_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_19.py)
    set_tests_properties(f16_keys_19_python PROPERTIES LABELS "f16;19b;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 19b Python test (f16_keys_19_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
