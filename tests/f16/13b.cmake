# F16 ticket 13b: the indexed overflow draw of the Transparency pass and the every-frame transparent ICB (directive S7) --
# portable doctests and source scans, no GPU; no shader changes.  Included by the glob at the end of tests/CMakeLists.txt,
# after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_overflow_indexed.cpp)
