# F16 ticket 22 (closure round, attempt 7): the allocation check of the activation rigs ("GPU allocations during measured frames", box
# 22:213).  Stdlib Python test, no GPU.  Included by the glob at the end of tests/CMakeLists.txt, after PYTHON3_EXECUTABLE exists.
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_activation_allocations_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_activation_allocations.py)
    set_tests_properties(f16_activation_allocations_python PROPERTIES LABELS "f16;22d;python" TIMEOUT 300)
endif()
