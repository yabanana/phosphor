# F16 ticket 23b: the opaque depth copy (portable doctests) and the backend of the depth-copy keys (stdlib Python test, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests and PYTHON3_EXECUTABLE exist.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_opaque_depth_copy.cpp)

# The backend test runs the backend in process against a fake renderer script (a temporary folder, no GPU, no lock).
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_depth_copy_check_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_depth_copy_check.py)
    set_tests_properties(f16_depth_copy_check_python PROPERTIES LABELS "f16;23b;python" TIMEOUT 300)
endif()
