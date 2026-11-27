# F16 ticket 24 (engine side): transmission routing and the raster-transport draw path -- portable doctests and the Metal syntax check of
# the routing header, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_transmission_route.cpp)

find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_24_msl_route
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_CURRENT_LIST_DIR}/msl/24_transmission_route.metal)
    set_tests_properties(f16_24_msl_route PROPERTIES LABELS "f16;24" TIMEOUT 300)
endif()
