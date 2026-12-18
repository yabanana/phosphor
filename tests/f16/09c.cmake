# F16 ticket 09b (runner side, brief 09c): the OIT-1 / OIT-2 keys module (stdlib Python test, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after PYTHON3_EXECUTABLE exists.

# The test loads the real key registry and runs the runner in plan mode only (temporary folders, no GPU process, no lock).
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_keys_09b_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_09b.py)
    set_tests_properties(f16_keys_09b_python PROPERTIES LABELS "f16;09c;python" TIMEOUT 300)
endif()
