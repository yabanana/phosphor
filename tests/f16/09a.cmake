# F16 ticket 09a: the Transparency pass core -- portable doctests and the Metal syntax check of the new shader file, no GPU.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_transparency_pass.cpp)
