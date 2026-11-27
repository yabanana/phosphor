# F16 ticket 39, engine side: textured decals with analytic gradients.  Portable doctests, the MSL syntax check of the gradient maths and the
# textured loop, and the IR check of the strict maths; no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests
# exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_texture.cpp)

# renderer/decal_apply.h (the gradients, the textured blend and the row loop) as MSL with a local fetch (never part of the metallib), warnings
# are errors.
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_39_msl_decal_texture
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src
                ${CMAKE_CURRENT_LIST_DIR}/msl/39_decal_texture.metal)
    set_tests_properties(f16_39_msl_decal_texture PROPERTIES LABELS "f16;39" TIMEOUT 300)

    # F16 ticket 39 (T12): the strict decal maths keep contraction and reassociation off in MSL (IR on stdout; nothing is written).
    set(PHOSPHOR_39_FP_LOOSE "f(add|sub|mul|div) [a-z ]*(fast|contract|reassoc)")
    add_test(NAME f16_39_ir_fp_strict
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -Wall -Werror -S -emit-llvm -I ${CMAKE_SOURCE_DIR}/src
                ${CMAKE_CURRENT_LIST_DIR}/msl/39_decal_texture.metal -o -)
    set_tests_properties(f16_39_ir_fp_strict PROPERTIES LABELS "f16;39" TIMEOUT 300
        PASS_REGULAR_EXPRESSION "fmul nnan ninf nsz arcp afn float"
        FAIL_REGULAR_EXPRESSION "${PHOSPHOR_39_FP_LOOSE}|fmuladd|air\\.fma")
    # Its control: the same file with the one fast-math line must show the flags the check above rejects.
    add_test(NAME f16_39_ir_fp_strict_control
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -Wall -Werror -S -emit-llvm -DPHOSPHOR_39_IR_CONTROL -I ${CMAKE_SOURCE_DIR}/src
                ${CMAKE_CURRENT_LIST_DIR}/msl/39_decal_texture.metal -o -)
    set_tests_properties(f16_39_ir_fp_strict_control PROPERTIES LABELS "f16;39" TIMEOUT 300
        PASS_REGULAR_EXPRESSION "${PHOSPHOR_39_FP_LOOSE}")
endif()
