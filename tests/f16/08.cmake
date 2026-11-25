# F16 ticket 08: transparent candidate list -- portable doctests and the Metal syntax check of the new kernels, no GPU.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_transparent_candidates.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../test_transparent_list_check.cpp)
