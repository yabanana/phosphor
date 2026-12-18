# F16 ticket 02: frozen GPU layouts, flags, argument tables and the function-constant budget (portable doctests, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_f16_layouts.cpp)
