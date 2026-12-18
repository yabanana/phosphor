# F16 ticket 01a: band tool, quiet gate, GPU lock and archive metrics (CPU-only Python tests; none starts a GPU process).
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_band_python
             COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_band.py)
    add_test(NAME f16_archive_metrics_python
             COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_archive_metrics.py)
    add_test(NAME f16_quiet_gate_python
             COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_quiet_gate.py)
    add_test(NAME f16_gpu_lock_python
             COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_gpu_lock.py)
    set_tests_properties(f16_band_python f16_archive_metrics_python f16_quiet_gate_python f16_gpu_lock_python
                         PROPERTIES TIMEOUT 300 LABELS "f16;01a;python")
endif()
