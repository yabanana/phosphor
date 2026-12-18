# F16 ticket 28 (engine side): liquids with a scene-depth thickness (RAS-4) -- the thickness source of the material description, the
# SceneStore flag and liquid count, the path helpers of the raster transport, portable doctests and the Metal syntax check of the liquid
# helpers, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_raster_transport_liquid.cpp)

find_program(PHOSPHOR_XCRUN xcrun)
if(APPLE AND PHOSPHOR_XCRUN)
    add_test(NAME f16_28_msl_liquid
        COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
                -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders
                ${CMAKE_CURRENT_LIST_DIR}/msl/28_raster_transport_liquid.metal)
    set_tests_properties(f16_28_msl_liquid PROPERTIES LABELS "f16;28" TIMEOUT 300)
endif()
