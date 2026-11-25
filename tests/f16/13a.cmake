# F16 ticket 13a: indexed overflow, part a -- portable doctests and the Metal syntax check of the skip vertex stages, no GPU.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_overflow_skip.cpp)
