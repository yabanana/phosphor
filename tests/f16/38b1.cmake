# F16 ticket 38b1: constant decals in the base-module resolve and the guides kernel.  Portable doctests, two Metal syntax checks and the
# decal-module text test, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_apply.cpp ${CMAKE_CURRENT_LIST_DIR}/../test_decal_sites.cpp)

# renderer/decal_apply.h as MSL (never part of the metallib), warnings are errors.
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_38b1_msl_decal_apply
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src
                ${CMAKE_CURRENT_LIST_DIR}/msl/38b1_decal_apply.metal)
    set_tests_properties(f16_38b1_msl_decal_apply PROPERTIES LABELS "f16;38b1" TIMEOUT 300)
endif()
