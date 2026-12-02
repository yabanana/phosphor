# F16 ticket 46 (brief 46a3): the final-battery manifest files of briefs 01a-13b1 and the support files (stdlib Python test, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt.
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_battery_manifest_python
             COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_battery_manifest.py)
    set_tests_properties(f16_battery_manifest_python PROPERTIES TIMEOUT 300 LABELS "f16;46a3;python")
endif()
