# F16 ticket 06: blend mode end to end (portable doctests, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_blend_mode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../test_scene_store_blend.cpp)
