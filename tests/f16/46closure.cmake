# F16.46 (closure attempt 7): the Python tests of the closure tools that no earlier registration file runs (battery row 2.2 found them
# unregistered on 2026-12-15).  No GPU process.  Included by the glob at the end of tests/CMakeLists.txt.
#   test_f16_battery_closure.py   patch-run, prebuild, binary identity, quiet gate, presets toolchain (WP BAT; also imported by 46a)
#   test_f16_closure_merge.py     the 46c fragment merge (tools/f16_closure_merge.py)
#   test_f16_sv_scripts.py        the SV_SCRIPTS registry of check-manifest / plan (decision D1)
#   test_f16_backend_validation.py the shader-validation backend rule (decision D1)
#   test_f16_o7_sweep.py          the per-frame GPU allocation sweep of the decal rigs (ticket 42; numpy)
if(PYTHON3_EXECUTABLE)
    foreach(_f16_closure_test battery_closure closure_merge sv_scripts backend_validation)
        add_test(NAME f16_${_f16_closure_test}_python
            COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_${_f16_closure_test}.py
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(f16_${_f16_closure_test}_python PROPERTIES LABELS "f16;46closure;python" TIMEOUT 300)
    endforeach()
else()
    message(STATUS "F16.46 closure Python tests skipped: python3 not found")
endif()
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_o7_sweep_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_o7_sweep.py
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(f16_o7_sweep_python PROPERTIES LABELS "f16;46closure;python" TIMEOUT 300)
else()
    message(STATUS "F16.46 closure Python test (f16_o7_sweep_python) skipped: uv with an offline numpy cache is not available "
                   "(probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
