# F16 ticket 27b (engine side): raster transport of volumes -- the foreground test from the opaque depth copy and the off-screen
# fallback; portable doctests and the Metal syntax check of the foreground helpers, no GPU.  Included by the glob at the end of
# tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_raster_transport_foreground.cpp)

find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_27b_msl_foreground
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_CURRENT_LIST_DIR}/msl/27b_raster_transport_foreground.metal)
    set_tests_properties(f16_27b_msl_foreground PROPERTIES LABELS "f16;27b" TIMEOUT 300)
endif()
