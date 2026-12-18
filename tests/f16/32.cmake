# F16 ticket 32: the particle depth ordering (portable doctests: the order maths, the reference, the stand-in of the five kernels, the
# check field, the dump, the graph pass, the orbit rig and the launcher; no GPU).  Included by the glob at the end of
# tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_order.cpp)

# The five order kernels, warnings are errors (the metallib itself is built without -Werror), as 31a registers f16_31a_msl_particles.
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_32_msl_particle_order
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_SOURCE_DIR}/shaders/particle_order.metal)
    set_tests_properties(f16_32_msl_particle_order PROPERTIES LABELS "f16;32" TIMEOUT 300)
endif()
