# F16 ticket 38a: the guide capture (portable doctests, the Metal syntax check of the kernel and the backend's Python test; no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests and PYTHON3_EXECUTABLE exist.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_guide_capture.cpp)
