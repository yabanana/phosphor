# Report of brief 30b (writer, slot B, branch `f16/30b`, base 43d631547f)

Status: **written** (the ready script is GREEN at 2b3cbe3737; nothing needed a device; PAR-2 is a CPU key).

## Commits

| Step | Commit | What |
|---|---|---|
| 1 red | `6c391dbc` | item E `tools/test_f16_keys_30.py`, item D `tests/f16/30b.cmake`, item A as the red stub (`ACTIVATES = []  # F16 ticket 30 (red stub)`) |
| 2 | `b24c2706` | item C: `tests/test_particle_resim.cpp` (include `<cstdlib>`, helper `par2GravityFlipped()`, line 172 -> now line 182 `const double g   = par2GravityFlipped() ? 9.81 : -9.81; ...`) |
| 3 | `2b3cbe37` | item B (docstring, `validate_key` rule, `ctest_outcome` + `run_ctest` + `CTEST_CONTROL_ENV`) and item A's final `ACTIVATES = ["par2-ballistic", "pending:PAR-2:30"]` |
| 4 | (this report's commit) | `.scratch/f16/briefs/30b-report.md` |

`git diff --stat 43d63154..2b3cbe37`: `tests/f16/30b.cmake` +25, `tests/test_particle_resim.cpp` +11 -1, `tools/f16_check.py` +63 -3, `tools/f16_keys/30.py` +17, `tools/test_f16_keys_30.py` +337. No other file.

## Step 0 records (all as the brief says, one drift)

- branch `f16/30b`; `04.py:106` placeholder with `"controls": ["gravity-flipped"]`; `f16_check.py` anchors `:25`, `:68`, `:172`, `:601`, `:614`, `:624`; `tests/test_particle_resim.cpp` `:15`, `:23`, `:168`, `:172`; exactly one `TEST_CASE("F16.3 PAR-2` (`:168`); absence checks (no `30.py`, no `30b.cmake`, none of the new names under tools/tests/src, no key of kind `ctest`) all printed nothing.
- Drift (recorded, not a stop): `key.kind == "ctest"` in `tests/test_transparency_validation.cpp` is at `:790`, the brief says `:789`.

## Red (step 1)

Build of `phosphor_tests` first, then `ctest -R '^(f16_par2_ballistic|f16_par2_ballistic_control|f16_keys_30_python)$'`: `f16_par2_ballistic` passed, the other two failed (as the brief says). `f16_ticket_ready.py 30b --red` (background): `f16_ticket_ready --red: recorded 2 failing tests at 6c391dbc56`; `build/f16-ready/red-30b.json` = `{"ticket": "30b", "sha": "6c391dbc567f...", "failing": ["f16_keys_30_python", "f16_par2_ballistic_control"]}`.

Recorded failure output (`build/f16-ready/ctest-release.log` of that run): `f16_par2_ballistic_control` = 1 failed ctest ("Required regular expression not found", doctest printed `test cases: 1 | 1 passed | 0 failed`); `f16_keys_30_python` = 1 failed ctest, `Ran 19 tests ... FAILED (failures=17, errors=5)`. Three messages:

1. `AttributeError: module 'f16_check' has no attribute 'ctest_outcome'` (Outcome tests a and b)
2. `AttributeError: module 'f16_check' has no attribute 'CTEST_CONTROL_ENV'` (Registration)
3. `AssertionError: 'pending' != 'active'` (Registry test_a; also `RegistryError not raised` for the ctest-name rule, `1 != 6` / `1 != 3` for the Backend and RealCtest runs)

Total: 2 failing ctests (`f16_par2_ballistic_control`, `f16_keys_30_python`) out of the 3 run.

## Green counts

- Step 2: `phosphor_tests -tc="F16.3*"` = `test cases: 28 | 28 passed | 0 failed`, assertions 718427 all passed; the PAR-2 case message unchanged (max error / bound = 0.987765, discrete closed form max 5.38581e-05 m). `ctest -R '^(f16_par2_ballistic|f16_par2_ballistic_control)$'` = 100% passed out of 2.
- Step 3: `python3 -I tools/test_f16_keys_30.py` = `Ran 19 tests in 6.096s OK`; ctest of `f16_keys_30_python|f16_check_python|f16_keys_12_python|f16_keys_13b_python|f16_keys_31a_python|f16_particle_check_python` = 100% passed out of 6; plan mode printed `# par2-ballistic: active (ticket 30, gate PAR-2)` and `planned 1 keys, 7 of 40 gates pending`.
- Ready script at 2b3cbe3737: release ctest `100% tests passed out of 166` (includes `phosphor_tests`, `f16_par2_ballistic`, `f16_par2_ballistic_control`, `f16_keys_30_python`, `f16_check_python`), ASan ctest `100% tests passed out of 1` (`phosphor_tests`, 332 s).

## Junit failure-message text of the installed CTest (4.5.1)

- RealCtest `test_a` (control run of a probe that fails by a missing `PASS_REGULAR_EXPRESSION`, exit status 1): `<failure message="Failed"/>` — asserted equal to `Failed` in the test and the test passed. Rule not loosened.
- RealCtest `test_d` (control run that sleeps past `TIMEOUT 5`): the run was recorded an invalid run (exit 6, stderr `control gravity-flipped ctest run is invalid`, `ctest_outcome` returned None, no `script-result.json`). The message text itself is not asserted by the test and the temporary folder is deleted by its cleanup, so I did not observe the literal; CTest's source writes `Timeout` there. The behaviour (not recorded as `Failed`) is what the test proves.

## Deviations

None from the brief's text. Mechanical: none needed in item E (written as given). Facts that differ from the brief's numbers: the base is newer than the brief's "10 -> 9 inactive rows" probe: plan mode now shows `7 of 40 gates pending` with the key (the red stub showed `8 of 40`), i.e. one fewer pending gate as the brief predicts, from a lower starting count. `tests/test_transparency_validation.cpp` line is `:790` not `:789`.

## Not sure about (file:line)

- `tools/f16_check.py:613-638` `ctest_outcome`: `import xml.etree.ElementTree as ET` is inside the function exactly as the brief gives it (the tests import it at module level). Not a problem for the ready script (lint and tidy green).
- The literal CTest message for a timeout (see above): from CMake source knowledge only.
- Linux CI behaviour of `env -u` and of the nested `ctest` of `RealCtest` is not checkable here (brief "What you cannot check").

## What you cannot check (as the brief lists)

The key through the runner on a real build directory (`f16_check.py --run`, a GPU job for the process set; not run); the Linux CI run; the battery's row 18. The orchestrator's gate 30B-PAR2-CTEST runs the two ctest commands on this slot's `build/f16-writer`, which is built at 2b3cbe37.

## Rules

No rule broken that I know of. No GPU process, no `--run`, no `PHOSPHOR_F16_CONTROL` exported in a shell, no amend, no `cp`/`mv`/`rm`, no heredoc, no redirection or pipe, no `cd`, no subagent. The only reads outside the slot were the brief, the review and the harness's background output files.

## Frozen for 46

- Key `par2-ballistic`: gate PAR-2, kind `ctest`, owner `30`, threshold `par2`, controls `["gravity-flipped"]`, scene None, gated True, `"ctest": "f16_par2_ballistic"`; module `tools/f16_keys/30.py`, `ACTIVATES = ["par2-ballistic", "pending:PAR-2:30"]` (the placeholder in `04.py:106` stays, retired). PAR-2 row = `{"keys": ["par2-ballistic"], "active": true}`.
- ctests (`tests/f16/30b.cmake`): `f16_par2_ballistic` (gate; pattern `test cases: *1 \| *1 passed \| *0 failed`), `f16_par2_ballistic_control` (env `PHOSPHOR_F16_CONTROL=gravity-flipped`; pattern `CHECK\( err <= bound \) is NOT correct!.*test cases: *1 \| *0 passed \| *1 failed`), `f16_keys_30_python`. Both doctest ctests use `--no-colors --abort-after=1 "--test-case=F16.3 PAR-2:*"`, TIMEOUT 300, labels `f16;30b`.
- `run_ctest` contract: gate run through `env -u PHOSPHOR_F16_CONTROL ctest --test-dir <binary dir> -R ^<ctest>$ --output-on-failure --output-junit <key dir>/ctest.xml`; each control through `env PHOSPHOR_F16_CONTROL=<control> ctest ...` into `<key dir>/control-<control>/ctest.xml` (log `ctest.log` beside it); `ctest_outcome(junit, test, code)` returns 0 (one test of that name, status `run`, no `<failure>`, exit 0), 1 (status `fail`, exactly one `<failure message="Failed"/>`, exit non-zero) or None = invalid run -> `CaptureFailed` (exit 6; message `<key>: gate|control <name> ctest run is invalid (ctest exit N; <junit> must hold exactly one run of <ctest>)`). The gate run stops the key before any control when invalid. `run_backend(command, log, timeout)` signature unchanged.
- Result fields: `script-result.json` = `{"exit": 0|1, "controls": {"gravity-flipped": 0|1}}`; `eval_backend` unchanged: `pass = exit == 0`, `controls.<name> = {"fails_gate": code == 1, "exit": code}`; a control that passes -> verdict exit 3.
- `validate_key` rule: a `ctest` key needs `ctest` as a string matching `[A-Za-z0-9_]+`.
- New line numbers in `tools/f16_check.py` (by name; old -> new): `validate_key` 133 -> 138 (the ctest rule is 178-180), `load_registry` 175 -> 183, `check_gate_coverage` 215 -> 223, `key_state` 225 -> 233, `gate_table` 234 -> 242, `select` 274 -> 282, `has_capture` 286 -> 294, `run_backend` 380 -> 388, `run_captures` 498 -> 506, `run_script` 542 -> 550, `self_check_outcome` 566 -> 574, `run_self_check` 576 -> 584, `CTEST_CONTROL_ENV` 610, `ctest_outcome` 613, `run_ctest` 601 -> 641, `eval_backend` 614 -> 674, `BUILTIN_EVALUATORS` 624 -> 684, `verdict` 645 -> 705, `run` 767 -> 827, `main` 822 -> 882.
- Battery: row 18 `rest` runs the key (needs the test targets built in the build directory), row 2's `ctest --test-dir {B}` runs both ctests; the 30b merge commit adds `tools/f16_battery/30b.json` with `"resolves": ["P5"]` when the manifest chain is merged (orchestrator).

## Ready-script output

```
f16_ticket_ready: 02:19:18 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 02:19:19 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 02:19:21 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 02:19:21 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 02:19:22 ctest release
f16_ticket_ready: 02:24:08 ctest asan
f16_ticket_ready: 02:29:40 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 30b: GREEN at 2b3cbe3737
```

Red run: `f16_ticket_ready --red: recorded 2 failing tests at 6c391dbc56`.
