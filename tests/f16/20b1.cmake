# F16 ticket 20b, runner side (brief 20b1): the Python test of the clip groups `blend*` of tools/f16_clip_check.py and of the keys of
# tools/f16_keys/20b.py; no GPU (a fake capture writes synthetic frames).  Included by the glob at the end of tests/CMakeLists.txt, after
# UV_EXECUTABLE and F15_PYTHON_PROBE_RESULT exist.
#
# The test needs numpy: exactly the command line of tests/f16/05.cmake (uv with the offline mitsuba + numpy cache, which the probe
# guarantees; neither the test nor a tool imports Mitsuba).
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_clip_blend_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_clip_blend.py)
    set_tests_properties(f16_clip_blend_python PROPERTIES LABELS "f16;20b1;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 20b1 Python test (f16_clip_blend_python) skipped: uv with an offline mitsuba + numpy cache is not "
                   "available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
