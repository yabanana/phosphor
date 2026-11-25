# F16 ticket 38b2: decals in the exact-module resolve and the material-binning classes.  Portable doctests and the Metal syntax check of the
# exact-decal module, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_exact_module.cpp)

# The exact-decal module as one translation unit, warnings are errors.  -Wno-unused-function only (the three unused texXf* helpers of the
# existing texture_transform*.h).  The flag comes from the App.cmake variable on purpose: a table without it fails here at the module's
# #error.  That variable exists only when App.cmake is included (the f16-writer-asan preset builds without the app).
find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN AND PHOSPHOR_BUILD_APP)
    add_test(NAME f16_38b2_msl_exact_decal_module
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror -Wno-unused-function
                ${PHOSPHOR_METAL_EXTRA_FLAGS_material_passes_exact_decals}
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_BINARY_DIR}/generated
                ${CMAKE_SOURCE_DIR}/shaders/material_passes_exact_decals.metal)
    set_tests_properties(f16_38b2_msl_exact_decal_module PROPERTIES LABELS "f16;38b2" TIMEOUT 300)
endif()
