# The transparency validation bench (portable doctests).
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_f16_bench_options.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../test_transparency_validation.cpp)
