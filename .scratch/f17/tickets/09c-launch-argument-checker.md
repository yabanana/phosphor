```json plan-ticket
{
 "id": "09c",
 "title": "Harness: launch_args_check, a CLI that feeds argv lists from a JSON file to the real parseLaunchOptions",
 "epic": "F17.0",
 "kind": "harness",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "its executable and its ctest entries are declared in tests/f17/09c.cmake, a file that only the tests/f17 glob of 02 includes (it calls add_test itself: the helpers of 02 register doctest and Python tests, not a tool)"
  }
 ],
 "needs": [],
 "decisions": [],
 "lane": "foundation",
 "owns": [
  "tools/launch_args_check/launch_args_check.cpp",
  "tools/launch_args_check/expect_exit.cmake",
  "tests/f17/09c.cmake",
  "tools/testdata/launch_args/accepted.json",
  "tools/testdata/launch_args/refused.json",
  "tools/testdata/launch_args/malformed.json"
 ],
 "anchors": [
  {
   "file": "src/core/launch_options.h",
   "find": "bool parseLaunchOptions(int argc, const char* const* argv, int benchCount,",
   "why": "the parser the tool calls, unchanged"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "if (!arg.starts_with(\"--\")) continue;",
   "why": "the parser starts at index 1 and silently skips a token that does not start with two dashes"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "error = \"unknown option \" + std::string(arg);",
   "why": "the message of an unknown option, expected by a fixture"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "if (!parseLaunchOptions(argc, argv, testBenchCount(), options_, error)) {",
   "why": "how the application calls the parser: the tool passes the same bench count"
  },
  {
   "file": "src/testbench/testbench.h",
   "find": "int testBenchCount();",
   "why": "the bench count of the application, in phosphor_core"
  },
  {
   "file": "CMakeLists.txt",
   "find": "add_executable(soc_model tools/soc_model/soc_model.cpp)",
   "why": "the three-statement pattern of a portable CLI tool that reads JSON"
  },
  {
   "file": "tests/f16/31a.cmake",
   "find": "add_test(NAME particle_resim_cli_pool COMMAND particle_resim_cli --scenario particles-pool --steps 600)",
   "why": "the pattern of a ctest that runs a portable CLI tool and matches its output"
  }
 ],
 "tests": [
  {
   "id": "f17_09c_accepts",
   "level": "L1",
   "mutant": "pass 0 as benchCount instead of testBenchCount(): the entry with --bench 1 prints 'REFUSED bench-one: --bench: expected 1..0' instead of 'ACCEPT bench-one'"
  },
  {
   "id": "f17_09c_refuses_unknown_option",
   "level": "L1",
   "mutant": "pass the entry's tokens as argv without a program name at index 0: the parser skips the single token and the tool prints 'ACCEPT unknown' instead of 'REFUSED unknown: unknown option --no-such-option'"
  },
  {
   "id": "f17_09c_refuses_missing_value",
   "level": "L1",
   "mutant": "print the error string of the previous entry: the line reads 'REFUSED no-value: unknown option --no-such-option' instead of 'REFUSED no-value: --frames requires a value'"
  },
  {
   "id": "f17_09c_refuses_cross_option_rule",
   "level": "L1",
   "mutant": "stop after the first refused entry: no line starting with 'REFUSED capture-without-frames:' is printed"
  },
  {
   "id": "f17_09c_refusal_exits_one",
   "level": "L1",
   "mutant": "return 2 for a refusal (the usage status): the run on refused.json exits 2 instead of 1 and the script reports 'exit 2, expected 1'"
  },
  {
   "id": "f17_09c_malformed_file_exits_two",
   "level": "L1",
   "mutant": "print the usage message and return 0: the run on malformed.json exits 0 instead of 2 and the script reports 'exit 0, expected 2'"
  },
  {
   "id": "f17_09c_malformed_file_is_usage_error",
   "level": "L1",
   "mutant": "treat an argv that is not an array as an empty argv: the tool prints 'ACCEPT bad' and exits 0 instead of printing 'entry 0: argv must be an array of strings' and exiting 2"
  },
  {
   "id": "f17_09c_notes_a_repeated_option",
   "level": "L1",
   "mutant": "count only adjacent repetitions: for the entry with --frames 30 --no-ui --frames 4 no line 'NOTE repeated: --frames occurs 2 times' is printed"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
`launch_args_check FILE` prints, for every argv list of a JSON file, whether the real `parseLaunchOptions` accepts it or the
message it refuses it with, without a device or a window.

## Contracts

**The parser** (first anchor): `bool parseLaunchOptions(int argc, const char* const* argv, int benchCount, LaunchOptions& out,
std::string& error)`. It returns false and sets `error` on malformed input, and it also applies the rules between options
(for example that a linear capture needs `--frames`). It reads `argv` from index 1 and skips every token that does not start
with `--` and is not the value of an option (second anchor). The application passes `testBenchCount()` (fourth and fifth
anchors). The tool includes `core/launch_options.h` and `testbench/testbench.h`, both in `phosphor_core`, and changes neither.

**Known limit, inherited from the parser (open item H8, verified in `src/core/launch_options.cpp` on 2026-12-13).** A
stray token that does not start with `--` is skipped (`if (!arg.starts_with("--")) continue;` at the top of the option
loop), so an entry such as `["--frames", "30", "stray"]` is accepted. The tool does not add a rule of its own: it reports
what the application would do. It checks the parser only; a combination the engine refuses later (capabilities of the
device) is not seen.

**Repeated options (open item G14).** The parser has no rule against an option given twice (no message of
`launch_options.cpp` speaks of a repetition): each branch assigns its field again. What a repetition means is therefore a
property of each option, and no F17 command may depend on it: `tools/f17_check.py` builds its control commands by replacing
(ticket 09a). The checker makes a repetition visible without judging it: for an entry in which a token that starts with
`--` occurs more than once it prints `NOTE <id>: <token> occurs <n> times` before the entry's verdict line (one line per
such token, in order of first occurrence). A `NOTE` does not change the exit status.

**Messages the fixtures rely on (open item H11, each read in `src/core/launch_options.cpp`).** `"unknown option " + arg`;
`arg + " requires a value"`; `"--bench: expected 1.." + benchCount`; a linear capture without `--frames`:
`Linear capture requires --render-path visibility and --frames`. They are confirmed by the green run of step 2, not before.

**Input file.** `{"entries": [{"id": "<text>", "argv": ["<token>", ...]}, ...]}`. `argv` holds the application arguments
**without** the program name. A value may hold an unresolved placeholder of its producer (`{FOLDER}/graph.dot` of a
runner key, `{OUT}/report.json` of a smoke command): the parser takes it as the value of its option and opens no file, so
the verdict is the one of the resolved command. The producers are `tools/f17_check.py plan --argv-json` (ticket 09a),
`tools/f17_smoke.py plan --argv-json` (ticket 09b) and `tools/phase_status.py check-manifest --argv-json` (ticket 00b). A file
that is not JSON, has no array `entries`, or has an entry without a string `id` or with an `argv` that is not an array of
strings is a usage error: one line on standard error `launch_args_check: <file name>: entry <index>: <what>` (for a bad
`argv`: `argv must be an array of strings`), nothing on standard output, exit 2.

**Behaviour.** For each entry, in file order, the tool builds `argv` as the program name `phosphor` followed by the entry's
tokens, clears the error string, and calls the parser with a fresh `LaunchOptions` and `testBenchCount()`. It prints
`ACCEPT <id>` or `REFUSED <id>: <error>`, one line per entry, then `launch args: <n> entries, <r> refused`. Exit 0 when `r`
is 0, 1 otherwise, 2 for a usage error (also: not exactly one argument). It never stops at the first refusal.

**Build.** The existing portable tools (sixth anchor) are three statements in the top-level `CMakeLists.txt`:
`add_executable(<name> tools/<name>/<name>.cpp)`, `target_link_libraries(<name> PRIVATE phosphor_core tinygltf)` (tinygltf
ships the `json.hpp` that `tools/soc_model/soc_model.cpp` includes as `<json.hpp>`), and
`target_compile_options(<name> PRIVATE ${PHOSPHOR_WARNINGS})`. This ticket uses the same three statements with the name
`launch_args_check` and the source `${CMAKE_SOURCE_DIR}/tools/launch_args_check/launch_args_check.cpp`, but writes them in
`tests/f17/09c.cmake`. Reason for the departure: `conventions.md` forbids editing `CMakeLists.txt` outside the contract
tickets, and the per-ticket registration file is the place rule M4 gives a ticket. Consequences: the target exists only when
`PHOSPHOR_BUILD_TESTS` is on (its default), the binary is `<build folder>/tests/launch_args_check`, and that path is the
value of the placeholder `{ARGS}`.

**Fixtures** (owned, in `tools/testdata/launch_args/`):
- `accepted.json`: entry `bench-one` with `["--bench", "1", "--frames", "30", "--no-ui", "--fixed-timestep", "--offscreen"]`,
  entry `empty` with `[]`, and entry `repeated` with `["--frames", "30", "--no-ui", "--frames", "4"]`.
- `refused.json`: entry `unknown` with `["--no-such-option"]`; entry `no-value` with `["--frames"]`; entry `bench-zero` with
  `["--bench", "0"]`; entry `capture-without-frames` with `["--capture-linear", "x.pfm"]`; then entry `still-checked` with
  `["--no-ui"]`, which must be printed as `ACCEPT still-checked` after the four refusals.
- `malformed.json`: `{"entries": [{"id": "bad", "argv": "not-a-list"}]}`.

**ctest entries** (in `tests/f17/09c.cmake`, each `LABELS "f17;09c"` and `TIMEOUT 300`, following the seventh anchor):

| name | command | property |
|---|---|---|
| `f17_09c_accepts` | `launch_args_check <source dir>/tools/testdata/launch_args/accepted.json` | `PASS_REGULAR_EXPRESSION "ACCEPT bench-one\nACCEPT empty\n"` |
| `f17_09c_notes_a_repeated_option` | the tool on `accepted.json` | `PASS_REGULAR_EXPRESSION "NOTE repeated: --frames occurs 2 times\nACCEPT repeated\nlaunch args: 3 entries, 0 refused"` |
| `f17_09c_refuses_unknown_option` | the tool on `refused.json` | `PASS_REGULAR_EXPRESSION "REFUSED unknown: unknown option --no-such-option"` |
| `f17_09c_refuses_missing_value` | the tool on `refused.json` | `PASS_REGULAR_EXPRESSION "REFUSED no-value: --frames requires a value"` |
| `f17_09c_refuses_cross_option_rule` | the tool on `refused.json` | `PASS_REGULAR_EXPRESSION "REFUSED capture-without-frames: .*\nACCEPT still-checked\nlaunch args: 5 entries, 4 refused"` |
| `f17_09c_refusal_exits_one` | `${CMAKE_COMMAND} -DTOOL=$<TARGET_FILE:launch_args_check> -DFILE=<refused.json> -DEXPECT=1 -P <source dir>/tools/launch_args_check/expect_exit.cmake` | none (the script fails with `exit <n>, expected 1`) |
| `f17_09c_malformed_file_is_usage_error` | the tool on `malformed.json` | `PASS_REGULAR_EXPRESSION "entry 0: argv must be an array of strings"` |
| `f17_09c_malformed_file_exits_two` | the same script with `-DFILE=<malformed.json> -DEXPECT=2` | none |

**The exit status is asserted, not only stated (review 09c-r1, m1).** `WILL_FAIL` is satisfied by any non-zero status and a
test with `PASS_REGULAR_EXPRESSION` ignores the status, so neither can tell exit 1 from exit 2, which tickets 00b and 03c
read. The owned script `tools/launch_args_check/expect_exit.cmake` runs
`execute_process(COMMAND ${TOOL} ${FILE} RESULT_VARIABLE code OUTPUT_QUIET ERROR_QUIET)` and ends with
`message(FATAL_ERROR "exit ${code}, expected ${EXPECT}")` unless `code` equals `EXPECT` as a number (a crash gives a
text, which is not equal). It lies beside the tool and not in `tests/f17/`, where the glob of ticket 02 would include it
as a registration file.

The counts 3, 5 and 4 are the numbers of entries of the two fixture files of this ticket. The entry `bench-zero` is refused
with `--bench: expected 1..<bench count>`; no test matches the number, because later tickets may add a bench.

## Steps
### Step 1 — Fixtures, registration and a stub, so that the red is a failing test
- **Do:** Write the three fixture files, `tools/launch_args_check/expect_exit.cmake` and `tests/f17/09c.cmake` (the three
  build statements and the eight ctest entries).
  Write `tools/launch_args_check/launch_args_check.cpp` as a stub whose `main` prints nothing and returns 0.
- **Red:** the writer build succeeds and `ctest --test-dir <writer build> -R f17_09c` fails all eight entries (the six whose
  `PASS_REGULAR_EXPRESSION` finds no output, and the two status entries, which report `exit 0, expected 1` and
  `exit 0, expected 2`). The red
  must be recorded at this commit: the ready script records a red only when the build succeeds.
- **Green:** after step 2.
- **Stop if:** the build does not create the target (the file is then not included by the glob of ticket 02).

### Step 2 — The tool
- **Do:** Replace the stub by the tool of Contracts. Read the file with `nlohmann::json` (`#include <json.hpp>`), catching
  its parse exception as a usage error.
- **Green:** `ctest --test-dir <writer build> -R f17_09c` reports all eight entries passed; `{ARGS}
  tools/testdata/launch_args/accepted.json` prints five lines (`ACCEPT bench-one`, `ACCEPT empty`, the `NOTE` line,
  `ACCEPT repeated`, `launch args: 3 entries, 0 refused`) and exits 0.
- **Stop if:** an entry of `accepted.json` is refused, or an entry of `refused.json` other than `still-checked` is accepted
  (print the tool's output: an option of the fixture was renamed, or the message differs from the one in the table).

### Step 3 — The limit, stated in the tool
- **Do:** Put the paragraph "Known limit" of Contracts and the input format into the usage text the tool prints on standard
  error when it is started without an argument.
- **Green:** `{ARGS}` without an argument exits 2 and its output contains `without the program name`.
- **Stop if:** the parser no longer skips a stray token (the limit paragraph is then wrong; report the new behaviour).

## Done when
The writer build succeeds; `ctest --test-dir <writer build> -R f17_09c` → eight entries passed; `{ARGS}
tools/testdata/launch_args/refused.json` → exit 1 with four `REFUSED` lines (writer, L1). Nothing runs on the device.

## Out of scope
Producing the JSON files (tickets 09a, 09b, 00b). New options (ticket 03a): once they exist their argv lists are checked by
this tool without a change to it. A stricter rule for stray tokens (a change to the parser, not to this tool).

## Cold-read answer key
- Files touched: the six files of `owns`.
- First red test: `f17_09c_accepts`, which fails because the stub prints nothing.
- Command that proves the ticket is written: `ctest --test-dir <writer build> -R f17_09c` with eight entries passed
  (two of them assert the statuses 1 and 2 through `expect_exit.cmake`).
- A repeated option is reported with a `NOTE` line and never refused.
- Stops: the target is not created; a fixture entry judged against the table; the parser no longer skips a stray token.
