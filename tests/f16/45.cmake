# F16 ticket 45: the cost rigs of decision 13 and the budget driver (portable doctests and a stdlib Python test, no GPU).
# Included by the glob at the end of tests/CMakeLists.txt, after phosphor_tests exists.
target_sources(phosphor_tests PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../test_f16_cost_rigs.cpp)
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_costs_python
             COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_costs.py)
    set_tests_properties(f16_costs_python PROPERTIES TIMEOUT 300 LABELS "f16;45;python")
endif()
