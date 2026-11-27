# F16 ticket 24 (brief 24b1): the backend of the route keys of tools/f16_keys/24.py (stdlib Python test, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after PYTHON3_EXECUTABLE exists.

# The backend test runs the backend in process against a fake renderer script (a temporary folder, no GPU, no lock).
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_route_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_route_check.py)
    set_tests_properties(f16_route_check_python PROPERTIES LABELS "f16;24;python" TIMEOUT 300)
endif()
