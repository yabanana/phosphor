# F16 ticket 04: transparency validation bench, runner and skeletons (portable doctests and Python tests, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests, UV_EXECUTABLE, F15_PYTHON_PROBE_RESULT and
# PYTHON3_EXECUTABLE exist.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_f16_bench_options.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../test_transparency_validation.cpp)
