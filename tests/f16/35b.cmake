# F16 ticket 35b: particle fog and soft fade (PAR-6, PAR-7) and the particle clip's rig.  Portable doctests and source scans
# (tests/test_particle_fog.cpp) and the CPU re-simulation of the new rigs, no GPU (the module keeps 33b's Metal syntax check,
# f16_33b_msl_particles_raster).  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_fog.cpp)

# The CPU re-simulation of the new rigs (ticket 35b "Fixtures": 12 particles at step 120; the clip's pool full at step 120, every later
# birth dropped).
add_test(NAME particle_resim_cli_fog COMMAND particle_resim_cli --scenario particles-fog --steps 120)
set_tests_properties(particle_resim_cli_fog PROPERTIES
    PASS_REGULAR_EXPRESSION "TOTALS steps 120 capacity 4096 alive 12 spawned 12 dropped 0 died 0"
    LABELS "f16;35b" TIMEOUT 300)
add_test(NAME particle_resim_cli_soft COMMAND particle_resim_cli --scenario particles-soft --steps 120)
set_tests_properties(particle_resim_cli_soft PROPERTIES
    PASS_REGULAR_EXPRESSION "TOTALS steps 120 capacity 4096 alive 12 spawned 12 dropped 0 died 0"
    LABELS "f16;35b" TIMEOUT 300)
add_test(NAME particle_resim_cli_lit_clip COMMAND particle_resim_cli --scenario particles-lit-sun/clip=1 --steps 360)
set_tests_properties(particle_resim_cli_lit_clip PROPERTIES
    PASS_REGULAR_EXPRESSION "TOTALS steps 360 capacity 30 alive 30 spawned 90 dropped 60 died 0"
    LABELS "f16;35b" TIMEOUT 300)
