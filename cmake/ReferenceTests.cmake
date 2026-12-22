# Probe for the numpy/Mitsuba reference tests.  Their packages exist only in the local uv cache
# (offline), so a missing cache skips them unless PHOSPHOR_REQUIRE_REFERENCE_TESTS is ON (CI).
# Also runs with `cmake -P` (tests/test_reference_test_gate.py).
option(PHOSPHOR_REQUIRE_REFERENCE_TESTS "Fail the configure step if the reference tests cannot be registered" OFF)

find_program(UV_EXECUTABLE uv)
set(F15_PYTHON_PROBE_RESULT 1)
if(UV_EXECUTABLE)
    execute_process(
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I -c "import mitsuba, numpy"
        RESULT_VARIABLE F15_PYTHON_PROBE_RESULT
        OUTPUT_QUIET ERROR_QUIET
        TIMEOUT 180)
endif()
if(PHOSPHOR_REQUIRE_REFERENCE_TESTS AND NOT F15_PYTHON_PROBE_RESULT EQUAL 0)
    message(FATAL_ERROR "PHOSPHOR_REQUIRE_REFERENCE_TESTS: uv cannot import mitsuba==3.9.1 and numpy offline "
                        "(probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
