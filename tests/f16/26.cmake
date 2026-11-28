# F16 ticket 26 (engine side): the raster transport of thin-walled glass -- portable doctests (tests/test_raster_transport.cpp) and the
# Metal syntax check of the shared arithmetic header, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after
# phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_raster_transport.cpp)

find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_26_msl_math
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_CURRENT_LIST_DIR}/msl/26_raster_transport_math.metal)
    set_tests_properties(f16_26_msl_math PROPERTIES LABELS "f16;26" TIMEOUT 300)
endif()
