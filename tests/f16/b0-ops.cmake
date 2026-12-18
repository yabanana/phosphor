# F16 B0 operations tooling: heavy lock, build wrapper, GPU-process watch, writer audit.
# Pure Python tests with fake processes and throwaway git repos; none starts a GPU process.
if(PYTHON3_EXECUTABLE)
    foreach(f16_b0_test IN ITEMS heavy_lock f16_build gpu_process_watch f16_writer_audit)
        add_test(NAME f16_b0_${f16_b0_test}
                 COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_${f16_b0_test}.py)
        set_tests_properties(f16_b0_${f16_b0_test} PROPERTIES TIMEOUT 120 LABELS "f16;b0;python")
    endforeach()
endif()
