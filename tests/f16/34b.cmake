# F16 ticket 34 (brief 34b): the backend of the particle collision keys (stdlib Python test, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after PYTHON3_EXECUTABLE exists.

# The backend test runs the backend in process against a fake renderer and a fake particle_resim_cli (a temporary folder, no GPU, no lock).
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_particle_collision_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_particle_collision_check.py)
    set_tests_properties(f16_particle_collision_check_python PROPERTIES LABELS "f16;34b;python" TIMEOUT 300)
endif()
