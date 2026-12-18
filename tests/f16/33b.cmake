# F16 ticket 33b: the particle raster of the Transparency pass (mesh shaders), its draw arguments, the unstaging of ticket 32's order and the
# two rigs oit-partial-render/particles=1 and particles-image-*/late=1.  Portable doctests and source scans, no GPU, plus the Metal syntax
# check of the new module (added with the shader).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_particle_raster.cpp)

# The new module type-checks with -Wall -Werror against the generated variants header (it declares no function constant).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_33b_msl_particles_raster
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/particles_raster.metal)
    set_tests_properties(f16_33b_msl_particles_raster PROPERTIES LABELS "f16;33b" TIMEOUT 300)
endif()
