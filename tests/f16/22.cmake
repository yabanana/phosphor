# F16 ticket 22, engine side: portable doctests and source scans of the BLEND gate, the readiness, the held frames, the controls and the
# activation rigs, no GPU (no shader changes, so no MSL syntax test).  Included by the glob at the end of tests/CMakeLists.txt, after
# phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_blend_gate.cpp)
