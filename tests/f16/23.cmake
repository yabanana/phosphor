# F16 ticket 23: the opaque colour pyramid (portable doctests; the Metal syntax checks and the backend's Python test are added by the
# steps that create their inputs).  Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_opaque_pyramid.cpp)
