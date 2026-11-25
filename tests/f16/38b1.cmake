# F16 ticket 38b1: constant decals in the base-module resolve and the guides kernel.  Portable doctests, two Metal syntax checks and the
# decal-module text test, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_apply.cpp ${CMAKE_CURRENT_LIST_DIR}/../test_decal_sites.cpp)
