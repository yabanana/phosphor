# The particle appearance contract (src/renderer/particle_appearance.h) and the two image rigs: portable doctests, the CPU re-simulation of the
# rigs and the MSL syntax check.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_particle_appearance.cpp)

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
