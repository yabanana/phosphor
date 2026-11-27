# F16 ticket 18b, engine side: portable doctests (CSM rules of blended casters) and the Metal syntax checks of the two CSM shader modules,
# no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_csm_blend.cpp)

find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    # Both modules include shaders/texture_transform_core.h, whose two pre-existing warnings (:84 and :111, an unused function and an
    # unneeded internal declaration) fail a plain -Werror at the base too: the two -Wno flags silence exactly those.
    add_test(NAME f16_18b_msl_shadows
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -Wno-unused-function
                     -Wno-unneeded-internal-declaration -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/shadows.metal)
    add_test(NAME f16_18b_msl_shadow_cache
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -Wno-unused-function
                     -Wno-unneeded-internal-declaration -fpreserve-invariance
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/shadow_cache.metal)
    set_tests_properties(f16_18b_msl_shadows f16_18b_msl_shadow_cache PROPERTIES LABELS "f16;18b" TIMEOUT 300)
endif()
