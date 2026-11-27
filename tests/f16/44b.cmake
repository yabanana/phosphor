# F16 ticket 44b (inherited defect D03): portable doctests of the "124-byte" scan and of ticket 02's payload pins, no GPU, no Apple header.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_rt_payload_pins.cpp)
