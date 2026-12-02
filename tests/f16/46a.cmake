# F16 ticket 46 (brief 46a): the final battery driver (stdlib Python test, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt.
# Included by the glob at the end of tests/CMakeLists.txt.
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_battery_python
             COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_battery.py)
    set_tests_properties(f16_battery_python PROPERTIES TIMEOUT 300 LABELS "f16;46a;python")
endif()
