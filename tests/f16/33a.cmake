# F16 ticket 33a: the particle appearance contract (src/renderer/particle_appearance.h), the two image rigs, the CPU export of engine-form
# dumps and the independent image reference (tools/f16_particles_reference.py): doctests, Python tests and the MSL syntax check, no GPU.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests, UV_EXECUTABLE and F15_PYTHON_PROBE_RESULT exist.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_particle_appearance.cpp)

# The numpy tests use exactly the command line of the F15 list (tests/CMakeLists.txt): uv with an offline mitsuba + numpy cache (the
# probe guarantees only that combination; the tool itself never imports Mitsuba).  The Python test starts phosphor_tests with a
# doctest filter to export the engine-form dumps, so ctest passes the binary path.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_particles_reference_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_particles_reference.py)
    set_tests_properties(f16_particles_reference_python PROPERTIES LABELS "f16;33a;python" TIMEOUT 300
                         ENVIRONMENT "F16_33A_TESTS_BINARY=$<TARGET_FILE:phosphor_tests>")
else()
    message(STATUS "F16 ticket 33a Python test (f16_particles_reference_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
