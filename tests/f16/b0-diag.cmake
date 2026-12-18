# F16-B0 diagnostic system (b0-spec section 2): collectors, triage, run record.  CPU only, no GPU process.
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_run_checked_self_test
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/run_checked.py --self-test)
    add_test(NAME f16_collect_unit
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_collect.py)
    add_test(NAME f16_triage_unit
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_triage.py)
endif()
