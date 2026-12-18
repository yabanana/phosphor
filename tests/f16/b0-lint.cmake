# F16-B0 lint tooling: trap linter (semgrep) and clang-tidy on added lines. CPU only, offline; both tests
# build throwaway git repositories under the system temp directory and never start a GPU process.
# Exit code 77 = skipped (semgrep or Homebrew LLVM missing).
if(PYTHON3_EXECUTABLE)
    add_test(NAME f16_trap_lint
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_trap_lint.py)
    set_tests_properties(f16_trap_lint PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    add_test(NAME f16_tidy_diff
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/test_f16_tidy_diff.py)
    set_tests_properties(f16_tidy_diff PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
