# F16 ticket 42: portable doctests of the decal temporal probe and the Metal syntax check of the key maths, no GPU.  Included by the glob
# at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_probe.cpp)

# renderer/decal_apply.h with the key as MSL (never part of the metallib), warnings are errors.
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_42_msl_decal_key
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src
                ${CMAKE_CURRENT_LIST_DIR}/msl/42_decal_key.metal)
    set_tests_properties(f16_42_msl_decal_key PROPERTIES LABELS "f16;42" TIMEOUT 300)
endif()
