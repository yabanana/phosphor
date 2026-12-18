# F16 ticket 11: back-to-front order of the transparent candidate list -- portable doctests (the key and network maths, the
# kernels' data flow, the CPU reference, the self-check, the rigs, source scans) and, on macOS, the Metal syntax check of the
# order kernels; no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_transparent_order.cpp)

# The three order kernels type-check with -Wall -Werror against the generated variants header (as 08's three).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_11_msl_transparent_order
             COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                     -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders -I ${CMAKE_BINARY_DIR}/generated
                     ${CMAKE_SOURCE_DIR}/shaders/meshlet_transparent_order.metal)
    set_tests_properties(f16_11_msl_transparent_order PROPERTIES LABELS "f16;11" TIMEOUT 300)
endif()

# F16 closure round (attempt 7, WP OIT5): the transparent order ICB of the indexed overflow draw and the transparent list dump.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_transparent_order_icb.cpp)

# F16 closure round (attempt 7, WP OIT5, review R1): the proven bound of the order ICB, its sizing and the guard (behavioural).
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_transparent_order_bound.cpp)
