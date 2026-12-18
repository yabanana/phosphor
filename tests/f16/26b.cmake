# F16 ticket 26b (brief 26b): the bench rig clip-glass-orbit (portable doctests, tests/test_glass_clip.cpp) and the Python test of the
# clip groups `glass*` of tools/f16_clip_check.py and of the key and kinds of tools/f16_keys/26b.py; no GPU.  Included by the glob at
# the end of tests/CMakeLists.txt, after phosphor_tests, UV_EXECUTABLE and F15_PYTHON_PROBE_RESULT exist.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_glass_clip.cpp)

# The test needs numpy: exactly the command line of tests/f16/05.cmake (uv with the offline mitsuba + numpy cache, which the probe
# guarantees; neither the test nor a tool imports Mitsuba).
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_clip_glass_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_clip_glass.py)
    set_tests_properties(f16_clip_glass_python PROPERTIES LABELS "f16;26b;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 26b Python test (f16_clip_glass_python) skipped: uv with an offline mitsuba + numpy cache is not "
                   "available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
