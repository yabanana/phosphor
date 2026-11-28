# F16 ticket 43 (brief 43): the corpus runner of tools/f16_corpus.py, the transparency and transport matrix (stdlib Python test, no GPU, no corpus).
# Included by the glob at the end of tests/CMakeLists.txt, after PYTHON3_EXECUTABLE exists.

# The test builds synthetic models, images and reports in temporary folders; it starts no renderer and takes no lock.
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_corpus_python
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_corpus.py)
    set_tests_properties(f16_corpus_python PROPERTIES LABELS "f16;43;python" TIMEOUT 300)
endif()
