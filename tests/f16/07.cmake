# F16 ticket 07: explicit imageblocks in the graph, executor and pipeline cache (portable doctests, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_imageblock_capacity.cpp)
