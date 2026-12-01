# F16 ticket 19, engine side: portable doctests of the cull rigs (cull-classes, cull-lit-*, cull-mixed-overflow), of the order and the cap
# across cull classes, and source scans of the cull-mirrored control and of the Transparency pass render state, no GPU.  The shaders it
# changes are compiled by the MSL syntax tests of 09b, 12, 14a, 14b, 15a and 15b.  Included by the glob at the end of
# tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_cull_classes.cpp)
