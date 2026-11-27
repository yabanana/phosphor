# F16 ticket 18a, engine side: portable doctests (ray and light-list rules of blended instances) and the Metal syntax checks of the two RT
# shader files, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_rt_blend.cpp)

find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    # shaders/rt_intersections.metal includes shaders/texture_transform_core.h, whose two pre-existing warnings (:84 and :111, an unused
    # function and an unneeded internal declaration) fail a plain -Werror at the base too: the two -Wno flags silence exactly those.
    add_test(NAME f16_18a_msl_rt_intersections
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -Wno-unused-function
                     -Wno-unneeded-internal-declaration -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/rt_intersections.metal)
    add_test(NAME f16_18a_msl_rt_scene
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/rt_scene.metal)
    set_tests_properties(f16_18a_msl_rt_intersections f16_18a_msl_rt_scene PROPERTIES LABELS "f16;18a" TIMEOUT 300)
endif()
