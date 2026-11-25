# F16 ticket 32b: the backend of the particle-ordering keys (stdlib Python test, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests and PYTHON3_EXECUTABLE exist.
# The test runs the backend in process against a fake renderer script (a temporary folder, no GPU, no lock).
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_particle_order_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_particle_order_check.py)
    set_tests_properties(f16_particle_order_check_python PROPERTIES LABELS "f16;32b;python" TIMEOUT 300)
endif()
