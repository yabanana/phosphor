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

# The CPU re-simulation of the two image rigs (step 120: 12 and 16 particles, nothing dropped or dead).
add_test(NAME particle_resim_cli_image_sparse COMMAND particle_resim_cli --scenario particles-image-sparse --steps 120)
set_tests_properties(particle_resim_cli_image_sparse PROPERTIES
    PASS_REGULAR_EXPRESSION "TOTALS steps 120 capacity 4096 alive 12 spawned 12 dropped 0 died 0"
    LABELS "f16;33a" TIMEOUT 300)
add_test(NAME particle_resim_cli_image_dense COMMAND particle_resim_cli --scenario particles-image-dense --steps 120)
set_tests_properties(particle_resim_cli_image_dense PROPERTIES
    PASS_REGULAR_EXPRESSION "TOTALS steps 120 capacity 4096 alive 16 spawned 16 dropped 0 died 0"
    LABELS "f16;33a" TIMEOUT 300)

# The appearance contract in one MSL translation unit with the headers 33b's shader includes (never part of the metallib),
# warnings are errors.
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_33a_msl_particle_appearance
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_CURRENT_LIST_DIR}/msl/33a_particle_appearance.metal)
    set_tests_properties(f16_33a_msl_particle_appearance PROPERTIES LABELS "f16;33a" TIMEOUT 300)
endif()
