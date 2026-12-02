# F16 ticket 46 (brief 46a6): the final-battery manifest files of briefs 27b1, 27c, 28, 28a1, 29, 29a1, 29b, the pending items
# P10 / P11 and the marker at-27b1 (stdlib Python test, no GPU).  Included by the glob at the end of tests/CMakeLists.txt.
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_battery_manifest_d_python
             COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_battery_manifest_d.py)
    set_tests_properties(f16_battery_manifest_d_python PROPERTIES TIMEOUT 300 LABELS "f16;46a6;python")
endif()
