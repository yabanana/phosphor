# F16 ticket 31b (runner side, brief 31c): the backend of the particle pool keys (stdlib Python test, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after PYTHON3_EXECUTABLE exists.

# The backend test runs the backend in process against a fake renderer and a fake particle_resim_cli (temporary folders, no GPU, no lock).
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_particle_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_particle_check.py)
    set_tests_properties(f16_particle_check_python PROPERTIES LABELS "f16;31c;python" TIMEOUT 300)
endif()
