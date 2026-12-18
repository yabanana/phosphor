# F16 ticket 20a (engine side): the reactive-mask rules of the Transparency composite and the pane-room rig -- portable doctests and source
# scans, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.  The shader's MSL syntax ctest is
# 09a's f16_09a_msl_transparency (tests/f16/09a.cmake).
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_reactive_mask.cpp)
