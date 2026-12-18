# F16 ticket 13b (runner side, brief 13b1): the OVF-1 keys module (stdlib Python test, plan mode and synthetic captures, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after PYTHON3_EXECUTABLE exists.

if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_keys_13b_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_13b.py)
    set_tests_properties(f16_keys_13b_python PROPERTIES LABELS "f16;13b1;python" TIMEOUT 300)
endif()
