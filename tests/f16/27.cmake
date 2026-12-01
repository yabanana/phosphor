# F16 ticket 27 (engine side): raster transport through volumes -- the exit point of a thick fragment, the volume boundary, portable
# doctests and the Metal syntax check of the volume helpers, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after
# phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_raster_transport_volume.cpp)

find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_27_msl_volume
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_CURRENT_LIST_DIR}/msl/27_raster_transport_volume.metal)
    set_tests_properties(f16_27_msl_volume PROPERTIES LABELS "f16;27" TIMEOUT 300)
endif()
