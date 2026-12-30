# Runs TOOL on FILE and fails unless its exit status equals EXPECT (used by the f17_09c ctest entries).
execute_process(COMMAND ${TOOL} ${FILE} RESULT_VARIABLE code OUTPUT_QUIET ERROR_QUIET)
if(NOT code EQUAL EXPECT)
    message(FATAL_ERROR "exit ${code}, expected ${EXPECT}")
endif()
