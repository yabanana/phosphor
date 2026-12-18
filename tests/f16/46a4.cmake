# F16 ticket 46 (brief 46a4): the final-battery manifest files of briefs 14a-26c without 17b, 19, 26b (stdlib Python test, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt.
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_battery_manifest_b_python
             COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_battery_manifest_b.py)
    set_tests_properties(f16_battery_manifest_b_python PROPERTIES TIMEOUT 300 LABELS "f16;46a4;python")
endif()
