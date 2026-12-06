# F16 closure round (attempt 7, writer TESTS): the CPU pins of the new device checks (tests/test_closure_a7.cpp) and the Python tests of
# their backends (tools/f16_threadgroup_limits.py, tools/f16_forward_path_check.py); no GPU (fake renderer scripts), stdlib only.
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_closure_a7.cpp)

if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_threadgroup_limits_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_threadgroup_limits.py)
    set_tests_properties(f16_threadgroup_limits_python PROPERTIES LABELS "f16;46a7;python" TIMEOUT 120)
    add_test(NAME f16_forward_path_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_forward_path_check.py
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(f16_forward_path_check_python PROPERTIES LABELS "f16;46a7;python" TIMEOUT 120)
    add_test(NAME f16_lag_resets_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_lag_resets.py
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(f16_lag_resets_python PROPERTIES LABELS "f16;46a7;python" TIMEOUT 120)
else()
    message(STATUS "F16 closure Python tests (f16_threadgroup_limits_python, f16_forward_path_check_python, f16_lag_resets_python) skipped: python3 not found")
endif()

# Ticket 27c case (iv) (tools/f16_keys/27c.py): the key module of the routed volume beside a soft emitter; numpy, exactly the command line of
# tests/f16/05.cmake.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_27c_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_27c.py)
    set_tests_properties(f16_keys_27c_python PROPERTIES LABELS "f16;46a7;python" TIMEOUT 300)
else()
    message(STATUS "F16 closure Python test (f16_keys_27c_python) skipped: uv with an offline mitsuba + numpy cache is not available "
                   "(probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()

# Decision D12 (tools/f16_keys/18c.py): the key of the CSM froxel source with a ghost pane; the backend table of tools/f16_blend_ray.py needs numpy.
if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)
    add_test(NAME f16_keys_18c_python
        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
                python -I ${CMAKE_SOURCE_DIR}/tools/test_f16_keys_18c.py)
    set_tests_properties(f16_keys_18c_python PROPERTIES LABELS "f16;46a7;python" TIMEOUT 300)
else()
    message(STATUS "F16 closure Python test (f16_keys_18c_python) skipped: uv with an offline mitsuba + numpy cache is not available "
                   "(probe exit: ${F15_PYTHON_PROBE_RESULT})")
endif()
