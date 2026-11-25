# F16 ticket 31a: particle pool kernels, "Particle step" pass, particle bench and particle_resim_cli (portable doctests,
# Python tests and Metal syntax checks, no GPU).  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests
# exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_step.cpp)

# The CPU reference of the particle step on the `pool` fixture of ticket 30 (drops 0 + 205 + 2793 = 2998, 30-report.md).
add_test(NAME particle_resim_cli_pool COMMAND particle_resim_cli --scenario particles-pool --steps 600)
set_tests_properties(particle_resim_cli_pool PROPERTIES
    PASS_REGULAR_EXPRESSION "TOTALS steps 600 capacity 4096 alive [0-9]+ spawned [0-9]+ dropped 2998 died [0-9]+"
    LABELS "f16;31a" TIMEOUT 300)

# The runner module and the `omit` / `--frames` mechanics: exactly 04's uv command line and guard (UV_EXECUTABLE and
# F15_PYTHON_PROBE_RESULT exist when this file is included, see tests/f16/04.cmake).
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_31a_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_31a.py)
    set_tests_properties(f16_keys_31a_python PROPERTIES LABELS "f16;31a;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 31a Python test (f16_keys_31a_python) skipped: uv with an offline mitsuba + numpy cache is not available "
                   "(probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()

# W4-R4: the four shared maths headers in one MSL translation unit (never part of the metallib), warnings are errors.
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_31a_msl_fp_strict
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_CURRENT_LIST_DIR}/msl/31a_fp_strict.metal)
    set_tests_properties(f16_31a_msl_fp_strict PROPERTIES LABELS "f16;31a" TIMEOUT 300)
    # The particle kernels, warnings are errors (the metallib itself is built without -Werror).
    add_test(NAME f16_31a_msl_particles
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_SOURCE_DIR}/shaders/particles.metal)
    set_tests_properties(f16_31a_msl_particles PROPERTIES LABELS "f16;31a" TIMEOUT 300)
endif()
