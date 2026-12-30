# F17 ticket 09c: launch_args_check, a CLI that feeds argv lists from a JSON file to the real parseLaunchOptions.
# Included by the glob of ticket 02 in tests/CMakeLists.txt.
add_executable(launch_args_check ${CMAKE_SOURCE_DIR}/tools/launch_args_check/launch_args_check.cpp)
target_link_libraries(launch_args_check PRIVATE phosphor_core tinygltf) # tinygltf: nlohmann json.hpp
target_compile_options(launch_args_check PRIVATE ${PHOSPHOR_WARNINGS})

add_test(NAME f17_09c_accepts COMMAND launch_args_check ${CMAKE_SOURCE_DIR}/tools/testdata/launch_args/accepted.json)
set_tests_properties(f17_09c_accepts PROPERTIES
    PASS_REGULAR_EXPRESSION "ACCEPT bench-one\nACCEPT empty\n"
    LABELS "f17;09c" TIMEOUT 300)
add_test(NAME f17_09c_notes_a_repeated_option COMMAND launch_args_check ${CMAKE_SOURCE_DIR}/tools/testdata/launch_args/accepted.json)
set_tests_properties(f17_09c_notes_a_repeated_option PROPERTIES
    PASS_REGULAR_EXPRESSION "NOTE repeated: --no-ui occurs 2 times\nNOTE repeated: --frames occurs 2 times\nACCEPT repeated\nlaunch args: 3 entries, 0 refused"
    LABELS "f17;09c" TIMEOUT 300)
add_test(NAME f17_09c_refuses_unknown_option COMMAND launch_args_check ${CMAKE_SOURCE_DIR}/tools/testdata/launch_args/refused.json)
set_tests_properties(f17_09c_refuses_unknown_option PROPERTIES
    PASS_REGULAR_EXPRESSION "REFUSED unknown: unknown option --no-such-option"
    LABELS "f17;09c" TIMEOUT 300)
add_test(NAME f17_09c_refuses_invalid_module COMMAND launch_args_check ${CMAKE_SOURCE_DIR}/tools/testdata/launch_args/refused.json)
set_tests_properties(f17_09c_refuses_invalid_module PROPERTIES
    PASS_REGULAR_EXPRESSION "REFUSED invalid-module: --debug-material-module: expected exact, fast or exact-all, got 'bogus'\n"
    LABELS "f17;09c" TIMEOUT 300)
add_test(NAME f17_09c_refuses_missing_value COMMAND launch_args_check ${CMAKE_SOURCE_DIR}/tools/testdata/launch_args/refused.json)
set_tests_properties(f17_09c_refuses_missing_value PROPERTIES
    PASS_REGULAR_EXPRESSION "REFUSED no-value: --frames requires a value"
    LABELS "f17;09c" TIMEOUT 300)
add_test(NAME f17_09c_refuses_cross_option_rule COMMAND launch_args_check ${CMAKE_SOURCE_DIR}/tools/testdata/launch_args/refused.json)
set_tests_properties(f17_09c_refuses_cross_option_rule PROPERTIES
    PASS_REGULAR_EXPRESSION "REFUSED capture-without-frames: Linear capture requires --render-path visibility and --frames\nACCEPT still-checked\nlaunch args: 6 entries, 5 refused"
    LABELS "f17;09c" TIMEOUT 300)
add_test(NAME f17_09c_refusal_exits_one
    COMMAND ${CMAKE_COMMAND} -DTOOL=$<TARGET_FILE:launch_args_check> -DFILE=${CMAKE_SOURCE_DIR}/tools/testdata/launch_args/refused.json -DEXPECT=1
            -P ${CMAKE_SOURCE_DIR}/tools/launch_args_check/expect_exit.cmake)
set_tests_properties(f17_09c_refusal_exits_one PROPERTIES LABELS "f17;09c" TIMEOUT 300)
add_test(NAME f17_09c_malformed_file_is_usage_error COMMAND launch_args_check ${CMAKE_SOURCE_DIR}/tools/testdata/launch_args/malformed.json)
set_tests_properties(f17_09c_malformed_file_is_usage_error PROPERTIES
    PASS_REGULAR_EXPRESSION "entry 0: argv must be an array of strings"
    LABELS "f17;09c" TIMEOUT 300)
add_test(NAME f17_09c_malformed_file_exits_two
    COMMAND ${CMAKE_COMMAND} -DTOOL=$<TARGET_FILE:launch_args_check> -DFILE=${CMAKE_SOURCE_DIR}/tools/testdata/launch_args/malformed.json -DEXPECT=2
            -P ${CMAKE_SOURCE_DIR}/tools/launch_args_check/expect_exit.cmake)
set_tests_properties(f17_09c_malformed_file_exits_two PROPERTIES LABELS "f17;09c" TIMEOUT 300)
add_test(NAME f17_09c_not_json_exits_two
    COMMAND ${CMAKE_COMMAND} -DTOOL=$<TARGET_FILE:launch_args_check> -DFILE=${CMAKE_SOURCE_DIR}/tools/testdata/launch_args/not_json.json -DEXPECT=2
            -P ${CMAKE_SOURCE_DIR}/tools/launch_args_check/expect_exit.cmake)
set_tests_properties(f17_09c_not_json_exits_two PROPERTIES LABELS "f17;09c" TIMEOUT 300)

# Exercise all three budget rows with the same parser as the app.
if(PYTHON3_EXECUTABLE)
    set(f17_presets_file "${CMAKE_CURRENT_BINARY_DIR}/f17_presets.json")
    add_test(NAME f17_03c_write_presets
        COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/tools/f17_presets.py argv-json --out "${f17_presets_file}")
    set_tests_properties(f17_03c_write_presets PROPERTIES LABELS "f17;03c" FIXTURES_SETUP f17_presets)
    add_test(NAME f17_03c_parse_presets COMMAND launch_args_check "${f17_presets_file}")
    set_tests_properties(f17_03c_parse_presets PROPERTIES LABELS "f17;03c;09c" FIXTURES_REQUIRED f17_presets
        PASS_REGULAR_EXPRESSION "ACCEPT preset-native\nACCEPT preset-temporal\nACCEPT preset-denoised\nlaunch args: 3 entries, 0 refused")
endif()
