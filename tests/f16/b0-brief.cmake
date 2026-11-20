# F16-B0: brief parser (tools/f16_brief.py), stdlib only, no GPU.
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_b0_brief_python COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/f16_brief.py --self-test)
endif()
