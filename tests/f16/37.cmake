# F16 ticket 37: decal tile mask pass (portable doctests and the Metal syntax check, no GPU).  Included by the glob at the end
# of tests/CMakeLists.txt, after phosphor_tests exists.  Brief 37b appends its Python test to this file.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_decal_mask.cpp)
