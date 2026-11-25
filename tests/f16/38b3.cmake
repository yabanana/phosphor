# F16 ticket 38b1, runner side (brief 38b3): the Python tests of the analytic decal reference (`f16_reference.py decal`), of the DEC-1 / DEC-2 /
# DEC-3 backend (tools/f16_decal_check.py) and of the key module tools/f16_keys/38b1.py; no GPU (a fake renderer script in a temporary folder).
# Included by the glob at the end of tests/CMakeLists.txt, after UV_EXECUTABLE and F15_PYTHON_PROBE_RESULT exist.
#
# Both tests need numpy: exactly the command line of tests/f16/05.cmake (uv with the offline mitsuba + numpy cache, which the probe guarantees;
# neither test nor tool imports Mitsuba).
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_reference_decal_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_reference_decal.py)
    set_tests_properties(f16_reference_decal_python PROPERTIES LABELS "f16;38b1;python" TIMEOUT 300)
    add_test(NAME f16_decal_check_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_decal_check.py)
    set_tests_properties(f16_decal_check_python PROPERTIES LABELS "f16;38b1;python" TIMEOUT 300)
else()
    message(STATUS "F16 ticket 38b1 Python tests (f16_reference_decal_python, f16_decal_check_python) skipped: uv with an offline mitsuba + "
                   "numpy cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
