# F16 ticket 03: options, report schema 13, support-table entries and capture-signal ids (portable doctests, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_f16_options.cpp)
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_f16_report.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../test_f16_support_table.cpp)
