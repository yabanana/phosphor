# F16.46 (closure attempt 7, WP CSM): the Python test of tools/f16_csm_check.py (the judge of the CSM receiver-plane tap and of the solar filter).
# numpy only (the uv cache of the F15 probe), no GPU process.  Included by the glob at the end of tests/CMakeLists.txt.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_csm_check_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_csm_check.py)
    set_tests_properties(f16_csm_check_python PROPERTIES LABELS "f16;46csm;python" TIMEOUT 300)
else()
    message(STATUS "F16.46 CSM Python test (f16_csm_check_python) skipped: uv with an offline mitsuba + numpy "
                   "cache is not available (probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()

# F16.46 (closure attempt 7, WP CSM, review round 1): the red proof of tools/f16_battery/patches/ctrl_step.py 12.c2 (an evaluator error is never a
# red proof); stdlib only, no GPU process.
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_ctrl_step_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_ctrl_step.py
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(f16_ctrl_step_python PROPERTIES LABELS "f16;46csm;python" TIMEOUT 120)
else()
    message(STATUS "F16.46 CSM Python test (f16_ctrl_step_python) skipped: python3 not found")
endif()
