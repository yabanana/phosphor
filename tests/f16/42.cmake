# Portable doctests of the decal temporal probe, no GPU.  Included by the glob
# at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_probe.cpp)
