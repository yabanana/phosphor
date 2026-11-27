# F16 ticket 22 (runner side, brief 22b): the activation and absence backends and their keys (stdlib Python tests, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after PYTHON3_EXECUTABLE exists.

# Each test runs its backend in process against a fake renderer in a temporary folder (no GPU process, no lock) and loads the real key
# registry in plan mode; test_f16_activation_gate.py also covers the shared PNG module and the two allowlist lines.
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_activation_gate_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_activation_gate.py)
    set_tests_properties(f16_activation_gate_python PROPERTIES LABELS "f16;22b;python" TIMEOUT 300)
    add_test(NAME f16_absence_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_absence.py)
    set_tests_properties(f16_absence_python PROPERTIES LABELS "f16;22b;python" TIMEOUT 300)
endif()
