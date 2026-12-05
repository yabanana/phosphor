# F16 ticket 05: the independent blending-array reference (tools/f16_reference.py): its exported-snapshot doctest and its Python tests.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests, UV_EXECUTABLE and F15_PYTHON_PROBE_RESULT exist.
target_sources(phosphor_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../test_f16_reference_export.cpp)

# The numpy tests use exactly the command line of the F15 list (tests/CMakeLists.txt): uv with an offline mitsuba + numpy cache (the
# probe guarantees only that combination; the tool itself never imports Mitsuba).  The Python test starts phosphor_tests with a
# doctest filter to export the bench rigs, so ctest passes the binary path.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_reference_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_reference.py)
    set_tests_properties(f16_reference_python PROPERTIES LABELS "f16;05;python" TIMEOUT 300
                         ENVIRONMENT "F16_05_TESTS_BINARY=$<TARGET_FILE:phosphor_tests>")
else()
    message(STATUS "F16 ticket 05 Python test (f16_reference_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()

# Battery attempt 4, delegated decision D7 (2026-12-04): OIT-2's evaluator `oit_orders` (tools/f16_keys/05.py) judges the creation orders
# outside decision 12's depth-tie band.  Numpy Python test, no GPU process; same uv command line as above.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_05_orders_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_05_orders.py)
    set_tests_properties(f16_keys_05_orders_python PROPERTIES LABELS "f16;05;python" TIMEOUT 300)
else()
    message(STATUS "F16 decision D7 Python test (f16_keys_05_orders_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
