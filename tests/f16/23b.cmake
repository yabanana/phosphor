# F16 ticket 23b: the opaque depth copy (portable doctests) and the backend of the depth-copy keys (stdlib Python test, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests and PYTHON3_EXECUTABLE exist.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_opaque_depth_copy.cpp)
