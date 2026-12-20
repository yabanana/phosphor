```json plan-ticket
{
 "id": "02",
 "title": "Per-ticket registration: tests/f17 with the ctest helpers, Metal sources by glob, runner key modules",
 "epic": "F17.0",
 "kind": "harness",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "foundation",
 "owns": [
  "tests/CMakeLists.txt",
  "cmake/App.cmake",
  "tests/f17/02.cmake",
  "tests/f17/test_f17_registration.cpp",
  "tools/f17_registry.py",
  "tools/test_f17_registry.py",
  "tools/f17_keys/02.py",
  "tests/f17/msl/02_probe.metal"
 ],
 "anchors": [
  {
   "file": "tests/CMakeLists.txt",
   "find": "file(GLOB F16_TEST_REGISTRATIONS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/f16/*.cmake)",
   "why": "the per-ticket test registration block to copy for F17 (the last block of the file)"
  },
  {
   "file": "tests/CMakeLists.txt",
   "find": "add_test(NAME phosphor_tests COMMAND phosphor_tests)",
   "why": "the one ctest that runs every doctest case; the per-ticket ctests run the same binary with a case filter"
  },
  {
   "file": "tests/CMakeLists.txt",
   "find": "        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I -c \"import mitsuba, numpy\"",
   "why": "the configure-time probe of the numpy interpreter: the helper f17_add_python(... numpy ...) uses exactly this interpreter line"
  },
  {
   "file": "tests/f16/04.cmake",
   "find": "if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)",
   "why": "how an F16 registration file guards a numpy test and a stdlib test; the helpers wrap these two forms"
  },
  {
   "file": "cmake/App.cmake",
   "find": "    src/platform/metal/post_processor.cpp",
   "why": "the explicit source list of the application target phosphor (add_executable(phosphor ...)); the list itself is not edited"
  },
  {
   "file": "cmake/App.cmake",
   "find": "target_link_libraries(phosphor PRIVATE phosphor_core imgui metal_cpp \"-framework AppKit\")",
   "why": "the line right after the closing parenthesis of add_executable(phosphor ...): the F17 glob block of Step 3 is inserted directly below it"
  },
  {
   "file": "tests/f16/23.cmake",
   "find": "    add_test(NAME f16_23_msl_math",
   "why": "the F16 registration of an MSL syntax probe (compiler flags, include folders, the guard if(APPLE AND PHOSPHOR_XCRUN) two lines above it): the helper f17_add_msl wraps this form"
  }
 ],
 "tests": [
  {
   "id": "F17 02: the registration glob counts its files",
   "level": "L1",
   "mutant": "pass the literal 0 as PHOSPHOR_F17_REGISTRATIONS instead of the list length: the case reports 0 >= 1 and fails"
  },
  {
   "id": "test_02_duplicate_key_is_refused",
   "level": "L1",
   "mutant": "remove the uniqueness check of f17_registry.load: two modules defining the same key load without an error"
  },
  {
   "id": "test_02_count_is_derived",
   "level": "L1",
   "mutant": "return a literal count instead of len(keys) (return 2): after the third fixture module count_c.py (two keys) is added the count stays 2 instead of 4; counting modules instead of keys gives 3 and fails too"
  },
  {
   "id": "test_02_callables_survive_the_load",
   "level": "L1",
   "mutant": "deep-copy every spec through json in load: json.dumps raises TypeError (a function is not JSON serializable) and the test fails; copy.deepcopy instead keeps the function but copies the calls list, so after spec['evaluate'](7) the loaded spec['calls'] stays [] instead of [7] and the test fails too"
  },
  {
   "id": "f17_02_msl_probe",
   "level": "L0",
   "mutant": "swap the stem and the file argument inside f17_add_msl: the test name is built from the file path (f17_02_msl_tests/f17/msl/02_probe.metal), so no ctest named f17_02_msl_probe is registered any more (ctest -N lists no such name; the ready script of ticket 00a requires every listed test to be registered), and the compile command, if run, is given <source dir>/probe, which does not exist"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
A later F17 ticket adds its tests, its Metal sources and its runner keys by creating files of its own, without editing any file
that another ticket also edits, and registers its ctests under the names the generated briefs expect.

## Contracts
- **Who executes this ticket (review 02-r1, M1).** The orchestrator applies it directly on the phase branch, before ticket
  00a, and proves it with the commands of "Done when"; it has no generated brief and no ready record. Reason: ticket 00a is
  blocked by this one (its test is registered through the helper below), so the phase parameter of the ready script does
  not exist yet; the unchanged `tools/f16_ticket_ready.py` checks the branch `f16/<ticket>` and reads
  `phase/f16:.scratch/f16/briefs/<ticket>.md`, and `git ls-tree phase/f16 .scratch/f16/briefs/` lists a `02.md` there
  (the F16 ticket of the same id): started for this ticket it would judge it against an F16 brief. The same holds for
  tickets 00a and 00b (they change protected tools); the first ticket with a generated brief is the first one after them.
- Rule M4 of `.scratch/f17/method.md`; file locations and test names of `.scratch/f17/conventions.md` ("Test names and red
  runs"): the ctest of the doctest cases of ticket `<id>` is `f17_<id>_doctest`, the ctest of a Python test file is
  `f17_<id>_python` (a second Python file of the same ticket: `f17_<id>_python_<stem>`), the ctest of an MSL syntax probe
  is `f17_<id>_msl_<stem>` (rule R7).
- The F16 block at the first anchor is the model: a `CONFIGURE_DEPENDS` glob of `f16/*.cmake`, sorted, each file `include`d.
  The F17 block is appended directly after it (after its `endforeach()`, a blank line and a one-line `# F17 (ticket 02): ...`
  comment between them), at the end of `tests/CMakeLists.txt`, in this order: `find_program(PHOSPHOR_XCRUN xcrun)`, the three
  helper functions, `file(GLOB F17_TEST_REGISTRATIONS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/f17/*.cmake)`,
  `list(SORT F17_TEST_REGISTRATIONS)`, `foreach(f17_registration IN LISTS F17_TEST_REGISTRATIONS)` /
  `include(${f17_registration})` / `endforeach()`, the count definition. The helpers come before the loop because the included
  files call them; `PYTHON3_EXECUTABLE`, `UV_EXECUTABLE` and `F15_PYTHON_PROBE_RESULT` are already set higher up in the same
  file.
- **Helper 1** — `f17_add_doctest(<id> <source>...)`: `target_sources(phosphor_tests PRIVATE <each source>)` (the caller passes
  bare names relative to `tests/f17/`, as in `f17_add_doctest(02 test_f17_registration.cpp)`; the helper itself prefixes each
  one with `${CMAKE_SOURCE_DIR}/tests/f17/`), then
  `add_test(NAME f17_<id>_doctest COMMAND phosphor_tests "-tc=F17 <id>:*")` and
  `set_tests_properties(f17_<id>_doctest PROPERTIES LABELS "f17;<id>" TIMEOUT 300 FAIL_REGULAR_EXPRESSION "test cases: +0 \\|")`.
  The property is the zero-case guard: doctest exits 0 when its filter matches no case, so without the guard a renamed case
  would leave a green ctest that runs nothing. With no source argument the helper does not call `target_sources` at all (no
  call with an empty list: guard it with `if(ARGN)`) and only registers the ctest (the sources are then already part of
  `phosphor_tests`).
- **Helper 2** — `f17_add_python(<id> <stdlib|numpy> <script> [<stem>])`: `<script>` is a path relative to the repository
  root. `stdlib`: inside `if(PYTHON3_EXECUTABLE)`, `COMMAND ${PYTHON3_EXECUTABLE} -I ${CMAKE_SOURCE_DIR}/<script>`. `numpy`:
  inside `if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)` (fourth anchor), `COMMAND ${UV_EXECUTABLE} run --offline
  --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I ${CMAKE_SOURCE_DIR}/<script>` — the interpreter
  line of the third anchor, the only one the configure step proves to work offline; it is what `{NPY}` resolves to
  (ticket 00a). Name `f17_<id>_python` or `f17_<id>_python_<stem>`; the fourth argument is given for every Python file of a
  ticket after its first and is the `<stem>` of its file name `tools/test_<stem>.py` (the generated brief of ticket 00a
  derives the ctest name from the file name, so another word would name a ctest the brief does not list). Properties
  `LABELS "f17;<id>;python" TIMEOUT 300`. When
  the guard is false the helper prints one `message(STATUS "f17_<id>_python skipped: ...")` line, as the fourth anchor's file
  does. Any other second argument is `message(FATAL_ERROR ...)`.
- **Helper 3** — `f17_add_msl(<id> <stem> <file>)` (rule R7; request of the bloom lane): an MSL syntax probe, a `.metal`
  file compiled by the Metal compiler alone, never part of the metallib and never run on the GPU. `<file>` is a path
  relative to the repository root (a probe under `tests/f17/msl/`, or a shader under `shaders/`). The block runs
  `find_program(PHOSPHOR_XCRUN xcrun)` once; inside `if(APPLE AND PHOSPHOR_XCRUN)` the helper registers
  `add_test(NAME f17_<id>_msl_<stem> COMMAND ${PHOSPHOR_XCRUN} metal -std=metal4.0 -fsyntax-only -Wall -Werror
  -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/shaders ${CMAKE_SOURCE_DIR}/<file>)` with
  `LABELS "f17;<id>;msl" TIMEOUT 300` — the command, the flags and the guard of `tests/f16/23.cmake` (sixth anchor). When
  the guard is false it prints one `message(STATUS "f17_<id>_msl_<stem> skipped: no Metal compiler")` line. A ticket
  lists the ctest name as a test id (level L0); the generated brief keeps it out of the red list, because the probed file
  is written after the red commit (ticket 00a).
- A registration file may still call `add_test` itself (ticket 09c registers the tests of its own tool); the helpers are the
  default so that the names cannot drift.
- **Count definition.** After the loop: `list(LENGTH F17_TEST_REGISTRATIONS F17_REGISTRATION_COUNT)` and
  `set_source_files_properties(${CMAKE_SOURCE_DIR}/tests/f17/test_f17_registration.cpp PROPERTIES COMPILE_DEFINITIONS
  PHOSPHOR_F17_REGISTRATIONS=${F17_REGISTRATION_COUNT})`: the definition is set on the one source that reads it. A
  definition of the whole target (`target_compile_definitions(phosphor_tests ...)`) would be part of every compile command
  of the test binary, so each ticket that adds a `tests/f17/<id>.cmake` would change the value and rebuild every test
  source in both writer builds. The property applies because the block and the target `phosphor_tests` are in the same
  directory scope (`tests/CMakeLists.txt`; an `include`d file does not open a new scope).
- `cmake/App.cmake` lists the application sources one by one (fifth anchor). F17 Metal sources are named
  `src/platform/metal/post_f17_*.cpp`; one `file(GLOB … CONFIGURE_DEPENDS …)` of that pattern is added to the same target
  `phosphor` by `target_sources`, in the four lines Step 3 gives verbatim, below the `target_link_libraries(phosphor ...)`
  line (the explicit list inside `add_executable(phosphor ...)` is not edited).
  The syntax check already globs `src/platform/metal/*.cpp`, so it needs no change. Portable F17 code is header-only
  (`src/renderer/post/*.h`, conventions rule R6): the source list of `phosphor_core` needs no glob and is not touched.
- `tools/f17_registry.py`: `load(folder) -> dict` imports every `<folder>/*.py` in name order (through
  `importlib.util.spec_from_file_location`, module name `f17_keys_<stem>`); each module defines `KEYS: dict[str, dict]`; a
  module without `KEYS` raises `ValueError("<file>: no KEYS dict")`; a key defined by two modules raises
  `ValueError("key <name>: defined by <file a> and <file b>")`. `<file>`, `<file a>` and `<file b>` are base file names
  (`dup_a.py`, not a path); `<file a>` is the module loaded first in name order. The returned dict maps each key name to THE SAME spec object
  the module holds (no copy: a spec carries callables, which ticket 09a calls). `count(folder)` is `len(load(folder))`. No
  test anywhere asserts the total number of keys.

## Steps
### Step 1 — Stubs and tests
- **Do:** Append the F17 block to `tests/CMakeLists.txt` with the three helpers, the glob, the sort, the `include` loop
  and the source property of the count definition, and with the stub line `set(F17_REGISTRATION_COUNT 0)` in place of the
  `list(LENGTH ...)` line. Create
  `tests/f17/test_f17_registration.cpp` with one case `F17 02: the registration glob counts its files` holding
  `CHECK(PHOSPHOR_F17_REGISTRATIONS >= 1);`. Create `tests/f17/02.cmake`:
  `f17_add_doctest(02 test_f17_registration.cpp)`, `f17_add_python(02 stdlib tools/test_f17_registry.py)`, and one more test
  that proves the guard's expression matches what doctest really prints for an empty filter:
  `add_test(NAME f17_02_zero_case_line COMMAND phosphor_tests "-tc=F17 02 no such case*")` with
  `PASS_REGULAR_EXPRESSION "test cases: +0 \\|"` and `LABELS "f17;02"`. Create `tests/f17/msl/02_probe.metal` (the lines
  `#include <metal_stdlib>`, `using namespace metal;` and one kernel
  `kernel void f17_02_probe(texture2d<float, access::write> target, uint2 id [[thread_position_in_grid]]) {
  target.write(float4(0.0f), id); }`) and register it with `f17_add_msl(02 probe tests/f17/msl/02_probe.metal)` (ctest
  `f17_02_msl_probe`: the proof that the third helper builds a command the compiler accepts). Create `tools/f17_registry.py` as a stub
  (`load` returns `{}`, `count` returns 0), `tools/f17_keys/02.py` with `KEYS = {}` and the docstring
  `"""Runner keys of F17 ticket 02 (none). A key module defines KEYS: dict[str, dict], key name -> spec; tools/f17_registry.py
  loads every tools/f17_keys/*.py; the spec fields are defined by ticket 09a."""`, and `tools/test_f17_registry.py` with the
  three Python tests.
  `tools/test_f17_registry.py` is a plain script, no `unittest`: it inserts its own folder into `sys.path` before
  `import f17_registry` (`python3 -I` does not add the script's folder: `python3 -I -c "import sys; print(sys.flags.safe_path)"`
  prints `True`), defines the three functions named exactly as the three Python ids of the JSON `tests` (the prefix `test_02_`
  is the ticket id; the file name does not change it), and its `main()` calls them in that order, each inside
  `try/except Exception`, in a fresh `tempfile.TemporaryDirectory()`; it never reads the real `tools/f17_keys/`. Fixtures
  (files written by the test; distinct file names, so a module cached under `f17_keys_<stem>` cannot leak between tests):
  - `test_02_duplicate_key_is_refused`: `dup_a.py` = `KEYS = {"dup": {}}`, `dup_b.py` = `KEYS = {"dup": {}}`; asserts that
    `f17_registry.load(folder)` raises `ValueError` whose `str` is exactly `key dup: defined by dup_a.py and dup_b.py`.
  - `test_02_count_is_derived`: `count_a.py` = `KEYS = {"k1": {}}`, `count_b.py` = `KEYS = {"k2": {}}`; asserts
    `f17_registry.count(folder) == 2`; then writes `count_c.py` = `KEYS = {"k3": {}, "k4": {}}` and asserts
    `f17_registry.count(folder) == 4` (`python3 -I -c "print(len({'k1','k2'}), len({'k1','k2','k3','k4'}))"` prints `2 4`).
  - `test_02_callables_survive_the_load`: `call_a.py` = the lines `CALLS = []`, `def evaluate(x):` /
    `    CALLS.append(x)` / `    return len(CALLS)`, `KEYS = {"k1": {"evaluate": evaluate, "calls": CALLS}}`; with
    `spec = f17_registry.load(folder)["k1"]` asserts `spec["evaluate"](7) == 1` and then `spec["calls"] == [7]` (a copied
    spec holds a copied list that the module's function never appends to).
  The script prints one line `FAIL <name>: <reason>` per failing test (the reason is the assertion message or
  `<ExceptionType>: <text>`), in call order, and a last line `OK` (exit 0) or `FAILED <n>` (exit 1).
- **Red:** the writer build succeeds; `{TESTS} -tc="F17 02:*"` reports 1 case, 1 failed (`0 >= 1`); `{PY}
  tools/test_f17_registry.py` ends with `FAILED 3` (the duplicate is not refused, the count is 0 instead of 2, the loaded dict
  is empty). The ctests `f17_02_zero_case_line` and `f17_02_msl_probe` pass already (the helpers are not stubs; neither
  name is in the red list).
- **Green:** after steps 2 and 4.
- **Stop if:** the F16 glob block is not the last block of the file at the first anchor (the base is not the one this ticket
  was written for); or `f17_02_zero_case_line` fails (the zero-case guard would be blind: report the summary line doctest
  prints and stop, the expression has to follow it); or `f17_02_msl_probe` fails (report the compiler's diagnostic: the
  probe text above was not compiled when this ticket was written; do not edit the probe or the flags to make it pass); or
  `f17_02_msl_probe` is not registered (`ctest --test-dir <writer build> -N -R "^f17_02_msl_probe$"` lists 0 tests: the
  configure found no `xcrun`; this ticket is applied on the Mac, where it must exist).

### Step 2 — The count
- **Do:** Replace the stub line by `list(LENGTH F17_TEST_REGISTRATIONS F17_REGISTRATION_COUNT)`.
- **Green:** `{TESTS} -tc="F17 02:*"` reports `1 passed`; ctest `f17_02_doctest` passes.
- **Stop if:** the definition does not reach the test source (the case then does not compile: report, do not move the
  definition to the whole target).

### Step 3 — Metal sources by glob
- **Do:** In `cmake/App.cmake`, directly below the line
  `target_link_libraries(phosphor PRIVATE phosphor_core imgui metal_cpp "-framework AppKit")` (the line after the closing
  parenthesis of `add_executable(phosphor ...)`), insert a blank line, a one-line `# F17 (ticket 02): ...` comment and:
  `file(GLOB PHOSPHOR_F17_METAL_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/platform/metal/post_f17_*.cpp)`,
  `if(PHOSPHOR_F17_METAL_SOURCES)`, `    target_sources(phosphor PRIVATE ${PHOSPHOR_F17_METAL_SOURCES})`, `endif()`.
  The `if` keeps `target_sources` from being called with an empty list. Add no source file in this ticket (today the glob
  matches nothing: no `src/platform/metal/post_f17_*.cpp` exists).
- **Green:** `tools/f16_build.sh f16-writer` exits 0 (`cmake --build` re-runs the configure step because `cmake/App.cmake`
  changed; the log whose path the script prints contains `-- Configuring done` and no `CMake Error`), and `{SYNTAX}` exits 0.
- **Stop if:** the anchor line `target_link_libraries(phosphor PRIVATE ...)` is missing, or `add_executable(phosphor` is not
  in `cmake/App.cmake`; or the configure step fails on the new lines (report the `CMake Error` text of the log).

### Step 4 — Key registry
- **Do:** Write `load` and `count` of `tools/f17_registry.py` as in Contracts.
- **Green:** `{PY} tools/test_f17_registry.py` prints `OK`; ctest `f17_02_python` passes.
- **Stop if:** importing a module by path needs it on `sys.path` (a key module that imports a sibling tool then cannot load:
  report it; ticket 09a inserts `tools/` into `sys.path` before it calls `load`).

## Done when
ctest `f17_02_doctest`, `f17_02_zero_case_line`, `f17_02_python` and `f17_02_msl_probe` pass
(`ctest --test-dir <writer build> -R "^f17_02_"`, 4 tests); `{SYNTAX}` → exit 0. All are L0/L1 and are run by the
orchestrator, who applies this ticket on the Mac (see Contracts). On a machine without `xcrun` (Linux CI) the probe is not
registered, the configure prints `f17_02_msl_probe skipped: no Metal compiler` and the same command runs 3 tests: that is
not this ticket's Done when.

## Out of scope
The pass names, options and report fields (tickets 03a, 03b). The harness scripts themselves (tickets 00a, 00b). The key
format and the evaluators (ticket 09a). A glob for portable sources (none is needed: see Contracts).

## Cold-read answer key
- Files touched: the eight files of `owns`, nothing else. Applied by the orchestrator before ticket 00a, without a brief.
- First red test: `F17 02: the registration glob counts its files`, failing by value (`0 >= 1`) with the stub count; the
  Python script ends with `FAILED 3`.
- Command that proves the ticket is written: `ctest --test-dir <writer build> -R "^f17_02_"` with 4 tests passed.
- Helpers: `f17_add_doctest`, `f17_add_python`, `f17_add_msl`; the count is a property of one source file.
- Stops: F16 block missing at the anchor; the zero-case line of doctest not matched; the definition not visible to the test;
  the MSL probe fails or is not registered (no `xcrun`); `target_link_libraries(phosphor ...)` / `add_executable(phosphor`
  not in `cmake/App.cmake`; the configure step fails on the glob lines; modules not loadable by path.
- Step 3 is checked with `tools/f16_build.sh f16-writer` (exit 0, `-- Configuring done` in its log) and `{SYNTAX}` exit 0.
- Python tests: a plain script; fixtures `dup_a.py`/`dup_b.py`, `count_a.py`/`count_b.py`/`count_c.py` (counts 2 then 4),
  `call_a.py` (`spec["calls"] == [7]` after `spec["evaluate"](7)`).
