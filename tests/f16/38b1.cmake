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

    # The decal module as one translation unit, warnings are errors.  -Wno-unused-function only: the three unused texXf* helpers of the
    # existing texture_transform*.h (the precedent of every module of the metallib).
    add_test(NAME f16_38b1_msl_decal_module
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -Wno-unused-function
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_BINARY_DIR}/generated
                ${CMAKE_SOURCE_DIR}/shaders/material_passes_decals.metal)
    set_tests_properties(f16_38b1_msl_decal_module PROPERTIES LABELS "f16;38b1" TIMEOUT 300)
endif()

# The decal-module text test: the hook exists only in the decal module (stdlib Python, preprocessing only, no GPU).
if(APPLE AND PHOSPHOR_XCRUN AND PYTHON3_EXECUTABLE)
    add_test(NAME f16_38b1_decal_module_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_decal_module.py ${CMAKE_BINARY_DIR}/generated)
    set_tests_properties(f16_38b1_decal_module_python PROPERTIES LABELS "f16;38b1;python" TIMEOUT 300)
endif()
