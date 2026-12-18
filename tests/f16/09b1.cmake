# F16 ticket 09b1 (closure, decision on the 09b1.d3 control): the source pin of the OIT imageblock layout -- portable doctests, no GPU.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_oit_layout_pin.cpp)
