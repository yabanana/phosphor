# F16 ticket 31b: the particle readback check, the pool dump, the corruption switches and the pause rig (portable doctests, the
# corrupt kernels' syntax check and the CLI dump; no GPU).  Included by the glob at the end of tests/CMakeLists.txt, after
# phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_check.cpp)

# The CLI's pool dump on the `pool` fixture (31a's totals).  A pass regex alone ignores the exit status: the fail regex catches the
# CLI's error prefix.
add_test(NAME particle_resim_cli_dump
    COMMAND particle_resim_cli --scenario particles-pool --steps 600 --dump ${CMAKE_CURRENT_BINARY_DIR}/f16-31b-cli-dump)
set_tests_properties(particle_resim_cli_dump PROPERTIES
    PASS_REGULAR_EXPRESSION "TOTALS steps 600 capacity 4096 alive 4096 spawned 26980 dropped 2998 died 19886"
    FAIL_REGULAR_EXPRESSION "particle_resim_cli:"
    LABELS "f16;31b" TIMEOUT 300)

# The two negative-control kernels, warnings are errors (the metallib itself is built without -Werror), as 31a registers
# f16_31a_msl_particles.
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_31b_msl_particles_corrupt
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_SOURCE_DIR}/shaders/particles_corrupt.metal)
    set_tests_properties(f16_31b_msl_particles_corrupt PROPERTIES LABELS "f16;31b" TIMEOUT 300)
endif()
