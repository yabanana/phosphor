# F16 ticket 20b (engine side, brief 20b): the bench rig clip-blend-orbit, its orbit camera and the --debug-transparency-corrupt lag
# switch -- portable doctests and source scans, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests
# exists.  Brief 20b1 registers its Python test in its own tests/f16/20b1.cmake.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_blend_clip.cpp)
