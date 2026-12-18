# F16 ticket 34: the particle depth collision (engine side): the collision maths, the analytic plane of ParticleResim, the rules of the
# module, the bounce rigs, the kernel text and the launcher's rig commands (portable doctests, no GPU).  Included by the glob at the end
# of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_collide.cpp)

# The CLI's analytic-plane run with the per-step dumps on the bounce rig.  A pass regex alone ignores the exit status: the fail regex
# catches the CLI's error prefix.
add_test(NAME particle_resim_cli_bounce
    COMMAND particle_resim_cli --scenario particles-bounce --steps 248 --plane-collider 0
            --dump ${CMAKE_CURRENT_BINARY_DIR}/f16-34-cli-dump --dump-steps)
set_tests_properties(particle_resim_cli_bounce PROPERTIES
    PASS_REGULAR_EXPRESSION "TOTALS steps 248 capacity 4096 alive [0-9]+ spawned [0-9]+ dropped 0 died [0-9]+"
    FAIL_REGULAR_EXPRESSION "particle_resim_cli:"
    LABELS "f16;34" TIMEOUT 300)

# The depth kernel, warnings are errors (the metallib itself is built without -Werror), as 31a registers f16_31a_msl_particles.
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_34_msl_particles_collide
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_SOURCE_DIR}/shaders/particles_collide.metal)
    set_tests_properties(f16_34_msl_particles_collide PROPERTIES LABELS "f16;34" TIMEOUT 300)
endif()
