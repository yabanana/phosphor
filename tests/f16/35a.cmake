# F16 ticket 35a: particle lighting (PAR-5): the model, the lighting kernels, the lit rigs and the "Particle lighting" pass.  Portable doctests
# and source scans (tests/test_particle_light.cpp), the CPU re-simulation of the two lit rigs and the Metal syntax check of the new module,
# no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_light.cpp)

# The CPU re-simulation of the two lit rigs (ticket 35a "Fixtures", re-fixtured in the F16 closure attempt 7: 12 particles at step 120,
# 12 at step 256, nothing dropped or dead).
add_test(NAME particle_resim_cli_lit_sun COMMAND particle_resim_cli --scenario particles-lit-sun --steps 120)
set_tests_properties(particle_resim_cli_lit_sun PROPERTIES
    PASS_REGULAR_EXPRESSION "TOTALS steps 120 capacity 4096 alive 12 spawned 12 dropped 0 died 0"
    LABELS "f16;35a" TIMEOUT 300)
add_test(NAME particle_resim_cli_lit_gi COMMAND particle_resim_cli --scenario particles-lit-gi --steps 256)
set_tests_properties(particle_resim_cli_lit_gi PROPERTIES
    PASS_REGULAR_EXPRESSION "TOTALS steps 256 capacity 4096 alive 12 spawned 12 dropped 0 died 0"
    LABELS "f16;35a" TIMEOUT 300)

# F16 closure attempt 7 (PAR-5 re-fixture): gate (b)'s region-of-interest precondition of both lit fixtures on the CPU (the CLI's pools under
# the ticket's cameras, the device judge's bands; every judged PAR-5 variant must keep >= roi_min_fraction and the sun sheet must read both
# visibilities).  The ticket's sheets were void by construction (kept 0.7229 / 0.8861 / 0.4699, found on the device in attempts 4-6).
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_par5_fixture_roi
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/f16_particles_reference.py fixture-roi --cli $<TARGET_FILE:particle_resim_cli>)
    set_tests_properties(f16_par5_fixture_roi PROPERTIES LABELS "f16;35a;python" TIMEOUT 300)
endif()

# The lighting module as one translation unit, warnings are errors (its own pragma silences only the unused static helpers of the headers
# it includes; restir_common.h includes the generated variants header).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_35a_msl_particles_light
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/particles_light.metal)
    set_tests_properties(f16_35a_msl_particles_light PROPERTIES LABELS "f16;35a" TIMEOUT 300)
endif()
