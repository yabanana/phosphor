# The Python tests of the analytic decal references (`f16_reference.py decal`, also `--normal` and `--textured`) and of the decal device checks (tools/decal_check.py); no GPU (a
# fake renderer script in a temporary folder).
# Included by the glob at the end of tests/CMakeLists.txt, after UV_EXECUTABLE and F15_PYTHON_PROBE_RESULT exist.
#
# The tests need numpy: exactly the command line of tests/f16/05.cmake (uv with the offline mitsuba + numpy cache, which the probe guarantees;
# neither test nor tool imports Mitsuba).
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_reference_decal_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_reference_decal.py)
    set_tests_properties(f16_reference_decal_python PROPERTIES LABELS "f16;38b1;python" TIMEOUT 300)
    add_test(NAME f16_reference_decal_normal_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_reference_decal_normal.py)
    set_tests_properties(f16_reference_decal_normal_python PROPERTIES LABELS "f16;40;python" TIMEOUT 300)
    add_test(NAME f16_reference_decal_textured_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_reference_decal_textured.py)
    set_tests_properties(f16_reference_decal_textured_python PROPERTIES LABELS "f16;39;python" TIMEOUT 300)
    add_test(NAME decal_check_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_decal_check.py)
    set_tests_properties(decal_check_python PROPERTIES LABELS "python" TIMEOUT 600)
else()
    message(STATUS "F16 ticket 38b1 Python tests (f16_reference_decal*_python, decal_check_python) skipped: uv with an offline mitsuba + "
                   "numpy cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
