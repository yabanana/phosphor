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
  "tools/testdata/launch_args/malformed.json",
  "tools/testdata/launch_args/not_json.json"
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
   "mutant": "build argv from the entry's tokens alone, with argc = their number (no program name at index 0, nothing read past the array): the parser starts at index 1, so it never sees the single token and the tool prints 'ACCEPT unknown' instead of 'REFUSED unknown: unknown option --no-such-option'"
  },
  {
   "id": "f17_09c_refuses_without_message",
   "level": "L1",
   "mutant": "declare one error string before the entry loop and never clear it: the parser refuses ['--debug-material-module', 'bogus'] without writing the string, so the line reads 'REFUSED silent: unknown option --no-such-option' (the message of the entry before) instead of 'REFUSED silent: no message from the parser'"
  },
  {
   "id": "f17_09c_refuses_missing_value",
   "level": "L1",
   "mutant": "pass argc = number of the entry's tokens instead of that number + 1 (the program name is at index 0 but not counted): for ['--frames'] the parser sees no token and the tool prints 'ACCEPT no-value' instead of 'REFUSED no-value: --frames requires a value'"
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
   "id": "f17_09c_not_json_exits_two",
   "level": "L1",
   "mutant": "call nlohmann::json::parse without catching its exception: the run on not_json.json ends in std::terminate, execute_process returns a text instead of a number and the script reports 'exit <that text>, expected 2'"
  },
  {
   "id": "f17_09c_malformed_file_is_usage_error",
   "level": "L1",
   "mutant": "treat an argv that is not an array as an empty argv: the tool prints 'ACCEPT bad' and exits 0 instead of printing 'entry 0: argv must be an array of strings' and exiting 2"
  },
  {
   "id": "f17_09c_notes_a_repeated_option",
   "level": "L1",
   "mutant": "count only adjacent repetitions: the entry repeated has none, so no NOTE line is printed; also killed: keeping the counts in a std::map (alphabetical) or printing a NOTE at the second occurrence, which both print the --frames line before the --no-ui line"
  }
 ],
 "gates": [],
 "state": "merged"
}
```

## Objective
`launch_args_check FILE` prints, for every argv list of a JSON file, whether the real `parseLaunchOptions` accepts it or the
message it refuses it with, without a device or a window.

## Contracts

**The parser** (first anchor): `bool parseLaunchOptions(int argc, const char* const* argv, int benchCount, LaunchOptions& out,
std::string& error)`. It returns false on malformed input and sets `error` on almost every such path (one exception is
below: "A refusal without a message"), and it also applies the rules between options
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
such token, in order of first occurrence). A `NOTE` does not change the exit status. Counting rule (one reading, chosen):
every token of the entry's `argv` that starts with `--` is counted, compared as a whole string, wherever it stands; a token
that is the value of the option before it (`["--report", "--x"]`) counts too, because the tool does not know which options
take a value and does not duplicate the parser. `<n>` is written in decimal.

**Messages the fixtures rely on (open item H11, each read in `src/core/launch_options.cpp`).** `"unknown option " + arg`;
`arg + " requires a value"`; `"--bench: expected 1.." + benchCount`; a linear capture without `--frames`:
`Linear capture requires --render-path visibility and --frames`. They are confirmed by the green run of step 2, not before.
No earlier rule fires for `["--capture-linear", "x.pfm"]`: in the checks after the option loop, the lines before that rule
which read `captureLinear` each need another non-default field (`!out.denoisedFixture.empty()`, both captures set,
`captureLinearAccumulate>0`, or `captureLinearSignal` equal to one of 6..11 while its default is 0 in `launch_options.h`):
read with `grep -n "captureLinear" src/core/launch_options.cpp`, keeping the lines between the `unknown option` branch and the
`Linear capture requires` rule (checked 2026-12-20). The `--capture-linear` branch accepts `x.pfm` (not empty, no leading
`--`). The table therefore matches the whole message, not `.*`.

The entries of `accepted.json` are accepted by reading: the post-loop rules of `launch_options.cpp` that read `bench`,
`frames`, `benchmark()` (= `frames > 0`, `launch_options.h`), `ui`, `fixedTimestep` or `offscreen` each need another
non-default field, except `--offscreen requires --frames` (satisfied by `--frames 30`); `validateF16Options` reads none of
them (checked 2026-12-20 with a `python3 -I` scan of both files for those names). Step 2 confirms it.

**A refusal without a message.** The parser may return false without writing `error`: the branch of
`--debug-material-module` returns false for a value other than `exact`, `fast` or `exact-all` and writes nothing
(`if (!needString(v) || (v != "exact" && v != "fast" && v != "exact-all")) return false;`). The tool then prints
`REFUSED <id>: no message from the parser`.

**Input file.** `{"entries": [{"id": "<text>", "argv": ["<token>", ...]}, ...]}`. `argv` holds the application arguments
**without** the program name. A value may hold an unresolved placeholder of its producer (`{FOLDER}/graph.dot` of a
runner key, `{OUT}/report.json` of a smoke command): the parser takes it as the value of its option and opens no file, so
the verdict is the one of the resolved command. The producers are `tools/f17_check.py plan --argv-json` (ticket 09a),
`tools/f17_smoke.py plan --argv-json` (ticket 09b) and `tools/phase_status.py check-manifest --argv-json` (ticket 00b). A file
that is not JSON, has no array `entries`, or has an entry without a string `id` or with an `argv` that is not an array of
strings is a usage error: one line on standard error, nothing on standard output, exit 2. The tool checks the whole file
before it parses any entry (so a usage error prints no `ACCEPT`/`REFUSED` line) and reports only the first problem, in this
order and with these exact texts, where `<file>` is the argument exactly as given on the command line and `<index>` the
0-based position of the entry in `entries`:
- the file cannot be opened: `launch_args_check: <file>: cannot open`;
- the text is not JSON (the parse exception of `nlohmann::json`, caught): `launch_args_check: <file>: not JSON`;
- the top level is not an object with an array `entries`: `launch_args_check: <file>: no array "entries"`;
- entries are checked one at a time in file order, and within an entry `id` before `argv` (so a bad `argv` in entry 0 is
  reported before a bad `id` in entry 1); any string is a valid `id`, including an empty or a repeated one (the tool does
  not check uniqueness: its producers own their keys);
- an entry that is not an object, or has no string `id`: `launch_args_check: <file>: entry <index>: id must be a string`;
- an entry whose `argv` is missing or is not an array of strings: `launch_args_check: <file>: entry <index>: argv must be an
  array of strings`.
Not exactly one command-line argument is a usage error too: the usage text on standard error, nothing on standard output,
exit 2 (step 2 may print a one-line usage; step 3 gives it its final content).

**Behaviour.** For each entry, in file order, the tool builds `argv` as the program name `phosphor` followed by the entry's
tokens, with `argc` = number of tokens + 1 (the program name counts), declares a new empty `std::string` for the error
inside the loop (the parser never clears it), and calls the parser with a fresh `LaunchOptions` and `testBenchCount()`. It
prints on standard output, after the entry's `NOTE` lines, `ACCEPT <id>` or `REFUSED <id>: <error>` (`REFUSED <id>: no
message from the parser` when the parser returned false and the string is still empty), one line per entry, then
`launch args: <n> entries, <r> refused`. Exit 0 when `r` is 0, 1 otherwise, 2 for a usage error (Input file above). It never
stops at the first refusal.

**Build.** The existing portable tools (sixth anchor) are three statements in the top-level `CMakeLists.txt`:
`add_executable(<name> tools/<name>/<name>.cpp)`, `target_link_libraries(<name> PRIVATE phosphor_core tinygltf)` (tinygltf
ships the `json.hpp` that `tools/soc_model/soc_model.cpp` includes as `<json.hpp>`), and
`target_compile_options(<name> PRIVATE ${PHOSPHOR_WARNINGS})`. This ticket uses the same three statements with the name
`launch_args_check` and the source `${CMAKE_SOURCE_DIR}/tools/launch_args_check/launch_args_check.cpp`, but writes them in
`tests/f17/09c.cmake`. Reason for the departure: `conventions.md` forbids editing `CMakeLists.txt` outside the contract
tickets, and the per-ticket registration file is the place rule M4 gives a ticket. Consequences: the target exists only when
`PHOSPHOR_BUILD_TESTS` is on (its default), the binary is `<build folder>/tests/launch_args_check`, and that path is the
value of the placeholder `{ARGS}` (`conventions.md`, "Commands in tickets": `build/f16-writer/tests/launch_args_check`). The
folder follows from CMake's default: no `RUNTIME_OUTPUT_DIRECTORY` is set (`grep -n "OUTPUT_DIRECTORY" CMakeLists.txt
tests/CMakeLists.txt` finds nothing), `include()` keeps the scope of `tests/CMakeLists.txt`, so the executable lands in its
binary folder `<build folder>/tests`, beside `phosphor_tests`. The glob that includes the file is
`file(GLOB F17_TEST_REGISTRATIONS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/f17/*.cmake)` in `tests/CMakeLists.txt`
(ticket 02, merged).

**Fixtures** (owned, in `tools/testdata/launch_args/`):
- `accepted.json`: entry `bench-one` with `["--bench", "1", "--frames", "30", "--no-ui", "--fixed-timestep", "--offscreen"]`,
  entry `empty` with `[]`, and entry `repeated` with `["--no-ui", "--frames", "30", "--frames", "4", "--no-ui"]` (two
  repeated tokens whose order of first occurrence, `--no-ui` then `--frames`, differs from their alphabetical order and from
  the order of their second occurrence).
- `refused.json`, in this order: entry `unknown` with `["--no-such-option"]`; entry `silent` with
  `["--debug-material-module", "bogus"]` (directly after `unknown`, so that a stale string would show its message); entry
  `no-value` with `["--frames"]`; entry `bench-zero` with `["--bench", "0"]`; entry `capture-without-frames` with
  `["--capture-linear", "x.pfm"]`; then entry `still-checked` with `["--no-ui"]`, which must be printed as
  `ACCEPT still-checked` after the five refusals.
- `malformed.json`: `{"entries": [{"id": "bad", "argv": "not-a-list"}]}`.
- `not_json.json`: the single line `not json` (any text that is not JSON).

**ctest entries** (in `tests/f17/09c.cmake`, each `LABELS "f17;09c"` and `TIMEOUT 300`, following the seventh anchor):

| name | command | property |
|---|---|---|
| `f17_09c_accepts` | `launch_args_check <source dir>/tools/testdata/launch_args/accepted.json` | `PASS_REGULAR_EXPRESSION "ACCEPT bench-one\nACCEPT empty\n"` |
| `f17_09c_notes_a_repeated_option` | the tool on `accepted.json` | `PASS_REGULAR_EXPRESSION "NOTE repeated: --no-ui occurs 2 times\nNOTE repeated: --frames occurs 2 times\nACCEPT repeated\nlaunch args: 3 entries, 0 refused"` |
| `f17_09c_refuses_unknown_option` | the tool on `refused.json` | `PASS_REGULAR_EXPRESSION "REFUSED unknown: unknown option --no-such-option"` |
| `f17_09c_refuses_without_message` | the tool on `refused.json` | `PASS_REGULAR_EXPRESSION "REFUSED silent: no message from the parser\n"` |
| `f17_09c_refuses_missing_value` | the tool on `refused.json` | `PASS_REGULAR_EXPRESSION "REFUSED no-value: --frames requires a value"` |
| `f17_09c_refuses_cross_option_rule` | the tool on `refused.json` | `PASS_REGULAR_EXPRESSION "REFUSED capture-without-frames: Linear capture requires --render-path visibility and --frames\nACCEPT still-checked\nlaunch args: 6 entries, 5 refused"` |
| `f17_09c_refusal_exits_one` | `${CMAKE_COMMAND} -DTOOL=$<TARGET_FILE:launch_args_check> -DFILE=<refused.json> -DEXPECT=1 -P <source dir>/tools/launch_args_check/expect_exit.cmake` | none (the script fails with `exit <n>, expected 1`) |
| `f17_09c_malformed_file_is_usage_error` | the tool on `malformed.json` | `PASS_REGULAR_EXPRESSION "entry 0: argv must be an array of strings"` |
| `f17_09c_malformed_file_exits_two` | the same script with `-DFILE=<malformed.json> -DEXPECT=2` | none |
| `f17_09c_not_json_exits_two` | the same script with `-DFILE=<not_json.json> -DEXPECT=2` | none |

`<source dir>` is `${CMAKE_SOURCE_DIR}`; "the tool" is `COMMAND launch_args_check <source dir>/tools/testdata/launch_args/<file>`;
`<refused.json>`, `<malformed.json>` and `<not_json.json>` are the same full paths. Each quoted property is the CMake string
written in `09c.cmake` (`\n` is CMake's newline escape). CTest matches the regular expression against standard output and
standard error together (`cmake --help-property PASS_REGULAR_EXPRESSION`: "The test output (stdout or stderr) must match
this regular expression"), which is how the usage-error line of `f17_09c_malformed_file_is_usage_error` is seen.

**The exit status is asserted, not only stated (review 09c-r1, m1).** `WILL_FAIL` is satisfied by any non-zero status and a
test with `PASS_REGULAR_EXPRESSION` ignores the status, so neither can tell exit 1 from exit 2, which tickets 00b and 03c
read. The owned script `tools/launch_args_check/expect_exit.cmake` runs
`execute_process(COMMAND ${TOOL} ${FILE} RESULT_VARIABLE code OUTPUT_QUIET ERROR_QUIET)` and ends with
`message(FATAL_ERROR "exit ${code}, expected ${EXPECT}")` inside `if(NOT code EQUAL EXPECT)` (a numeric comparison: a crash
gives a text such as a signal description, which is never `EQUAL`). It lies beside the tool and not in `tests/f17/`, where
the glob of ticket 02 would include it as a registration file.

The counts 3, 6 and 5 are the numbers of entries of `accepted.json`, of `refused.json`, and of its refused entries (all but
`still-checked`): `python3 -I -c "a=['bench-one','empty','repeated'];r=['unknown','silent','no-value','bench-zero','capture-without-frames','still-checked'];print(len(a),len(r),len(r)-1)"`
→ `3 6 5`. The ctest entries are the ten rows of the table: seven with a `PASS_REGULAR_EXPRESSION`, three through
`expect_exit.cmake`:
`python3 -I -c "import re;t=open('.scratch/f17/tickets/09c-launch-argument-checker.md').read();r=re.findall('^[|] '+chr(96)+'f17_09c_[a-z_]+'+chr(96)+' [|](.*)[|]$',t,re.M);print(len(r),sum('PASS_REGULAR' in x for x in r))"`
→ `10 7`. The entry `bench-zero` is refused with `--bench: expected 1..<bench count>`; no test matches the number,
because later tickets may add a bench.

## Steps
### Step 1 — Fixtures, registration and a stub, so that the red is a failing test
- **Do:** Write the four fixture files, `tools/launch_args_check/expect_exit.cmake` and `tests/f17/09c.cmake` (the three
  build statements and the ten ctest entries of the table).
  Write `tools/launch_args_check/launch_args_check.cpp` as a stub whose `main` prints nothing and returns 0 (name its
  parameters only if used: the build has `${PHOSPHOR_WARNINGS}`).
- **Red:** before the first build, `python3 -I tools/f16_user_presets.py --worktree <the writer's worktree>` writes the
  `f16-writer` preset (`conventions.md`, "Commands in tickets"); then the writer build `tools/f16_build.sh f16-writer`
  succeeds and `ctest --test-dir build/f16-writer -R f17_09c --output-on-failure` fails all ten entries and prints `0% tests passed, 10 tests failed out of
  10`: the seven whose `PASS_REGULAR_EXPRESSION` finds no output, and the three status entries, whose output (shown only
  with `--output-on-failure` or `-V`; plain ctest prints the per-test `Failed` lines and the summary) reports
  `exit 0, expected 1`, `exit 0, expected 2` and `exit 0, expected 2`. The red must be recorded at this commit: the ready
  script records a red only when the build succeeds.
- **Green:** after step 2.
- **Stop if:** the build does not create the target (the file is then not included by the glob of ticket 02); fewer than
  ten entries are listed or fail.

### Step 2 — The tool
- **Do:** Replace the stub by the tool of Contracts. Read the file with `nlohmann::json` (`#include <json.hpp>`), catching
  its parse exception as the usage error `not JSON`.
- **Green:** `tools/f16_build.sh f16-writer`, then `ctest --test-dir build/f16-writer -R f17_09c` prints
  `100% tests passed, 0 tests failed out of 10`; `build/f16-writer/tests/launch_args_check
  tools/testdata/launch_args/accepted.json` prints (`ACCEPT bench-one`, `ACCEPT empty`,
  `NOTE repeated: --no-ui occurs 2 times`, `NOTE repeated: --frames occurs 2 times`, `ACCEPT repeated`,
  `launch args: 3 entries, 0 refused`: six lines) and exits 0.
- **Stop if:** an entry of `accepted.json` is refused, or an entry of `refused.json` other than `still-checked` is accepted
  (print the tool's output: an option of the fixture was renamed, or the message differs from the one in the table); the
  entry `silent` is refused with a message, or `capture-without-frames` with a message other than
  `Linear capture requires --render-path visibility and --frames` (the parser changed: report the message, do not edit
  the fixture or the table to match it).

### Step 3 — The limit, stated in the tool
- **Do:** Put the content of the paragraph "Known limit" of Contracts, in the tool's own condensed words (not verbatim: no
  dates, no open-item names; it must say that a token not starting with `--` is skipped and that only the parser is
  checked), and the input format (including the literal phrase "`argv` holds the application arguments without the program
  name") into the usage text the tool prints on standard error, with nothing on
  standard output and exit 2, when it is not started with exactly one argument.
- **Green:** `tools/f16_build.sh f16-writer`, then from the worktree root
  `python3 -I -c "import subprocess as s;r=s.run(['build/f16-writer/tests/launch_args_check'],capture_output=True,text=True);print(r.returncode,len(r.stdout),'without the program name' in r.stderr)"`
  prints `2 0 True`; `ctest --test-dir build/f16-writer -R f17_09c` still prints
  `100% tests passed, 0 tests failed out of 10`.
- **Stop if:** the parser no longer skips a stray token (the limit paragraph is then wrong; report the new behaviour).

## Done when
The writer build succeeds; `ctest --test-dir build/f16-writer -R f17_09c` → `100% tests passed, 0 tests failed out of 10`;
`build/f16-writer/tests/launch_args_check tools/testdata/launch_args/refused.json` → exit 1 (asserted by `f17_09c_refusal_exits_one`) with five `REFUSED` lines,
`ACCEPT still-checked` and `launch args: 6 entries, 5 refused`; the step-3 command prints `2 0 True` (writer, L1). Nothing
runs on the device.

## Out of scope
Producing the JSON files (tickets 09a, 09b, 00b). New options (ticket 03a): once they exist their argv lists are checked by
this tool without a change to it. A stricter rule for stray tokens (a change to the parser, not to this tool).

## Cold-read answer key
- Files touched: the seven files of `owns`.
- First red test: `f17_09c_accepts`, which fails because the stub prints nothing (all ten fail at step 1).
- Command that proves the ticket is written: `ctest --test-dir build/f16-writer -R f17_09c` with ten entries passed
  (three of them assert the statuses 1, 2 and 2 through `expect_exit.cmake`), plus the step-3 command printing `2 0 True`.
- A repeated option is reported with a `NOTE` line and never refused; every `--` token is counted, values included; NOTE
  lines in order of first occurrence (`--no-ui` before `--frames` in the fixture).
- Before the first build: `python3 -I tools/f16_user_presets.py --worktree <worktree>`; red read with `--output-on-failure`.
- A refusal without a parser message prints `REFUSED <id>: no message from the parser`; the error string is new per entry.
- Usage errors (file, JSON, `entries`, `id`, `argv`, argument count): one line or the usage text on standard error,
  nothing on standard output, exit 2.
- Stops: the target is not created or fewer than ten entries fail at step 1; a fixture entry judged against the table
  (including `silent` and the capture message); the parser no longer skips a stray token.
