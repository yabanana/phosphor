```json plan-ticket
{
 "id": "01",
 "title": "CI fails when the numpy/Mitsuba reference tests are absent",
 "epic": "R0",
 "kind": "harness",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "test-build",
 "owns": ["cmake/ReferenceTests.cmake","tests/test_reference_test_gate.py","tests/CMakeLists.txt",".github/workflows/ci.yml"],
 "shares": ["tests/CMakeLists.txt"],
 "anchors": [
  {"file":"tests/CMakeLists.txt","find":"set(F15_PYTHON_PROBE_RESULT 1)","why":"start of the probe that moves into the module"},
  {"file":"tests/CMakeLists.txt","find":"add_test(NAME f15_permutations_runner","why":"registration block of the plain Python tests, where the gate test is added"},
  {"file":".github/workflows/ci.yml","find":"branches: [main, 'claude/**']","why":"push trigger to extend"},
  {"file":".github/workflows/ci.yml","find":"- name: Metal host code syntax check (metal-cpp + SDK stubs)","why":"last step of the Linux job"}
 ],
 "tests": [
  {"id":"rf.01.required_probe_fails","level":"L1","mutant":"replace FATAL_ERROR by STATUS in the required branch: the script exits 0 with a failing probe"},
  {"id":"rf.01.optional_probe_skips","level":"L1","mutant":"make the required branch unconditional: a developer machine without uv no longer configures"}
 ],
 "gates": [
  {"id":"RF01-1","level":"L1","metric":"reference tests registered in the CI configure step versus the local configured tree","threshold":"equal test-name sets for the entries whose command uses uv --with","control":"configure with the option OFF and an empty cache: the set is empty"}
 ],
 "state": "draft"
}
```

## Classification

| Finding | Severity | Priority | Nature | Certainty |
|---|---|---|---|---|
| L12-03 | S3 | P1 (every later ticket relies on these tests) | contract change of the CI only; local behaviour preserved | deduced from the source; counted in a configured local tree; hosted runs not consulted |

## Objective
A CI run either executes the reference tests or fails.

## Evidence
- `tests/CMakeLists.txt:143-151`: `F15_PYTHON_PROBE_RESULT` starts at 1 and becomes 0 only if `uv run --offline ... --with mitsuba==3.9.1 --with numpy` imports both modules. The `else` branch at `:158-161` prints a `STATUS` line.
- The same variable guards the numpy branch of `f17_add_python` and the fragments of `tests/f16/*.cmake`.
- `.github/workflows/ci.yml:20-36` installs ninja and clang, never `uv`, and fills no Python cache.
- Counterexample: a runner with no `uv` configures successfully. In the local configured tree 71 of 242 registered tests use `uv --with`; that runner would register none of them and stay green.
- `.github/workflows/ci.yml:5`: pushes run only on `main` and `claude/**`. A `phase/*` branch without a pull request is not built.
- `CMakeLists.txt:41` and `:253-274`: `PHOSPHOR_SANITIZE` exists; no job uses it.

## Contracts
- With the option OFF (default), configuration without `uv` still succeeds and prints which tests are skipped.
- `UV_EXECUTABLE` and `F15_PYTHON_PROBE_RESULT` keep their names and meaning: the fragments in `tests/f16` and `tests/f17` read them.
- The probe uses exactly the command prefix of the tests (offline, Python 3.13, `mitsuba==3.9.1`, `numpy`).
- Test names do not change. The hosted macOS runner still compiles only and never runs the renderer.

## Solution
`cmake/ReferenceTests.cmake` holds the probe and one option, `PHOSPHOR_REQUIRE_REFERENCE_TESTS` (OFF). When ON and the probe fails, it stops with `FATAL_ERROR`. CI installs a pinned `uv`, fills the cache with one online run of the same packages, then configures with the option ON. The file works both through `include()` and with `cmake -P`, so it can be tested without configuring the project.

Rejected: a committed expected number of tests. It changes with every ticket and says less than the failed probe.

Rejected: making the tests always required. It would break a developer machine without the cache.

## Removable
Nothing. The probe block (12 lines) moves; one option is added.

## Callers, dependencies, risks
- Readers of the two variables: `tests/CMakeLists.txt`, `tests/f16/*.cmake`, `tests/f17/*.cmake`.
- Risk: a `mitsuba==3.9.1` wheel may be missing for a runner platform or Python 3.13. Not verified here.
- Risk: some reference tests may have run only on macOS so far.
- Risk: `phase/**` pushes consume macOS minutes; `concurrency` already cancels superseded runs.

## Metrics
- Initial: 71 of 242 registered tests depend on the cache; 0 CI jobs use the sanitizers.
- Target: with the option ON the name set equals the local one, or the configure step fails. Compare with `ctest --test-dir build -N`.

## Steps
### Step 1 — Move the probe into a testable module
- **Do:** create `cmake/ReferenceTests.cmake` with `find_program`, the probe and the option, first without the failing branch; include it from `tests/CMakeLists.txt` in place of the old block. Add `tests/test_reference_test_gate.py`, which runs `cmake -P` with a fake `uv` that exits 1.
- **Red:** `rf.01.required_probe_fails`: with the option ON the script exits 0; the test expects a non-zero exit.
- **Green:** after adding `FATAL_ERROR` both tests pass; the configured test names are unchanged.
- **Stop if:** any fragment reads the variables before the include.

### Step 2 — Make CI provide and require the packages
- **Do:** install a pinned `uv` in both jobs, run the import once online, configure with the option ON.
- **Red:** the same workflow without the prefetch step must fail at configure.
- **Green:** both jobs list the reference tests and pass.
- **Stop if:** a package has no wheel on a runner, or a reference test fails there. Record the case; do not turn the option off to hide it.

### Step 3 — Cover phase branches and the sanitizers
- **Do:** add `phase/**` to the push branches; add a Linux job with `-DPHOSPHOR_SANITIZE=ON -DPHOSPHOR_BUILD_APP=OFF` that runs `phosphor_tests`.
- **Red:** a deliberate out-of-bounds read on a throwaway branch makes the job fail.
- **Green:** the job passes on the base revision.
- **Stop if:** the base revision reports a sanitizer error: it is a new finding with its own ticket, not a suppression.

## Verification
- Regression: configured test-name sets before and after, option OFF, on a machine with the cache.
- Formal proof: not applicable; the rule has four cases (option × probe), all covered by the test.
- CPU: the two `rf.01` tests, then the full suite. Device: none.

## Done when
- `python3 tests/test_reference_test_gate.py` exits 0.
- `cmake -S . -B build -G Ninja` and `ctest --test-dir build -N` give the same names as the base.
- A CI run shows the reference tests executed and the sanitizer job green. Pushing is done by the coordinator.

## Rollback
Revert the three commits independently, last first. Step 1 must not be reverted while CI passes the option.

## Out of scope
- Two unregistered tests pass today when run directly: `tools/test_f15_encoding_check.py` and `tools/test_f15_chess_subsurface_reference.py`. Their status, with `test_f12_gi_cost.py` and `test_temporal_metric.py`, belongs to 98.
- Release-mode tests in CI: follow-up of this ticket, after the cost of a second build is known.

## Cold-read answer key
- Files touched: the four owned files.
- First red test: `rf.01.required_probe_fails` fails because the script exits 0.
- Command that proves the ticket is written: `python3 tests/test_reference_test_gate.py`.
- Stops: missing wheel, reference test failing on a runner, sanitizer error on the base.
