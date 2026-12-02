# F16 ticket 46 (brief 46a5): the final-battery manifest files of briefs 17b, 19, 19b, 26b, 27, 27a1, 27b, 30, 30b, 31a-35b1, 36-45, B0
# (no GPU; uv + numpy for the decal and clip command checks).  Included by the glob at the end of tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_battery_manifest_c_python
             COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                     python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_battery_manifest_c.py)
    set_tests_properties(f16_battery_manifest_c_python PROPERTIES LABELS "f16;46a5;python" TIMEOUT 300)
endif()
