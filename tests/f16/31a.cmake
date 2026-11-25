# F16 ticket 31a: particle pool kernels, "Particle step" pass, particle bench and particle_resim_cli (portable doctests,
# Python tests and Metal syntax checks, no GPU).  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests
# exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_particle_step.cpp)

# W4-R4: the four shared maths headers in one MSL translation unit (never part of the metallib), warnings are errors.
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_31a_msl_fp_strict
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_CURRENT_LIST_DIR}/msl/31a_fp_strict.metal)
    set_tests_properties(f16_31a_msl_fp_strict PROPERTIES LABELS "f16;31a" TIMEOUT 300)
endif()
