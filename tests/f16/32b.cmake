# The backends of the particle keys on the plain interpreter (no GPU).  Included by the glob at the end of tests/CMakeLists.txt.
# The tests run the backends in process against stub programs in a temporary folder.
if(PYTHON3_EXECUTABLE)
    add_test(NAME particle_run_python COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_particle_run.py)
    add_test(NAME f16_particle_order_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_particle_order_check.py)
    set_tests_properties(particle_run_python f16_particle_order_check_python PROPERTIES LABELS "f16;32b;python" TIMEOUT 300)
endif()
