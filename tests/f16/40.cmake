# F16 ticket 40, engine side: decal normals as volume gradients and decal emission.  Portable doctests, the MSL syntax check of the normal and
# emission maths and the IR check of the strict maths; no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests
# exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_normal.cpp)

# renderer/decal_apply.h (the normal gradient, the sums and the row loop) as MSL with a local fetch (never part of the metallib), warnings are
# errors.
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_40_msl_decal_normal
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src
                ${CMAKE_CURRENT_LIST_DIR}/msl/40_decal_normal.metal)
    set_tests_properties(f16_40_msl_decal_normal PROPERTIES LABELS "f16;40" TIMEOUT 300)

    # F16 ticket 40 (T10): the strict decal maths keep contraction and reassociation off in MSL (IR on stdout; nothing is written).
    set(PHOSPHOR_40_FP_LOOSE "f(add|sub|mul|div) [a-z ]*(fast|contract|reassoc)")
    add_test(NAME f16_40_ir_fp_strict
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -Wall -Werror -S -emit-llvm -I ${CMAKE_SOURCE_DIR}/src
                ${CMAKE_CURRENT_LIST_DIR}/msl/40_decal_normal.metal -o -)
    set_tests_properties(f16_40_ir_fp_strict PROPERTIES LABELS "f16;40" TIMEOUT 300
        PASS_REGULAR_EXPRESSION "fmul nnan ninf nsz arcp afn float"
        FAIL_REGULAR_EXPRESSION "${PHOSPHOR_40_FP_LOOSE}|fmuladd|air\\.fma")
    # Its control: the same file with the one fast-math line must show the flags the check above rejects.
    add_test(NAME f16_40_ir_fp_strict_control
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -Wall -Werror -S -emit-llvm -DPHOSPHOR_40_IR_CONTROL -I ${CMAKE_SOURCE_DIR}/src
                ${CMAKE_CURRENT_LIST_DIR}/msl/40_decal_normal.metal -o -)
    set_tests_properties(f16_40_ir_fp_strict_control PROPERTIES LABELS "f16;40" TIMEOUT 300
        PASS_REGULAR_EXPRESSION "${PHOSPHOR_40_FP_LOOSE}")
endif()
