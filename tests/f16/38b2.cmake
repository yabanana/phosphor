# F16 ticket 38b2: decals in the exact-module resolve and the material-binning classes.  Portable doctests and the Metal syntax check of the
# exact-decal module, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_exact_module.cpp)
