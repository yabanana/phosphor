# Brief 18a1 report (runner side of ticket 18a)

Status: written, ready script GREEN at 2bd0c1d68a. No GPU process was run.

## Commits
- Step 0 (no commit): every anchor found by its text; no line drift beyond the brief's numbers.
- Step 1 red 3b386def: tests/f16/18a1.cmake, tools/test_f16_blend_ray.py (B1, B2), tools/test_f16_keys_18a.py (K1-K4), inert stub tools/f16_blend_ray.py. `f16_ticket_ready --red` recorded 2 failing tests (f16_blend_ray_python, f16_keys_18a_python) at 3b386defb1.
- Step 2 294bc366: fixtures (COVERAGE_SCENARIOS etc.) and the analytic coverage truth with the R16 ring; Coverage class F1-F5 in tools/test_f15_shadow_reference.py.
- Step 3 1dfcc2f3: f15 key `coverage-shadow-panes-sun@rt` (9 lines) and the two test insertions (C++ 2 lines, Python 3 lines). Gate numstat 2/0, 9/0, 3/0.
- Step 4 6389ea9d: tools/f16_blend_ray_check.sh, tools/f16_blend_ray.py (real), tests B3-B7 appended.
- Step 5 2bd0c1d6: tools/f16_keys/18a.py (13 keys).
- Step 6: this report.

## Red failures (quoted from a run at the red state, K tests; B1/B2 were not run individually at red, only through the ready script)
- K1: `AssertionError: '18a' not found in ['04', '05', ... '42']`
- K2: `AssertionError: 'pending:SHD-1:18a' not found in {... retired ...}`
- K4: `f16_check.RegistryError: unknown key 'shd1-coverage@rt'`
- K3 passes at red (it is the control: without the module the placeholders are pending, which is true with or without the module file).
- B1/B2: fail on the empty tables / `main` returning 3 (ready --red counted the test as failing).

## Green counts
- test_f16_blend_ray.py: 32 tests OK (B1 6, B2 8, B3 4, B4 6, B5 2, B6 3, B7 3). test_f16_keys_18a.py: 4 OK.
- test_f15_shadow_reference.py class Coverage: F1-F5 OK (F5 after the key landed; the ctest `f15_shadow_reference_python` passed).
- `f15_check_python` 149.9 s passed, `f15_shadow_reference_python` passed. Doctest `F15.3 the bench and the runner*` passed, `F16 04*` 20 cases passed (count line unchanged). Registry-consumer ctest line: 19 of 19 passed.
- Ready script: lint, tidy, builds, ctest release and asan, shaders syntax check: GREEN at 2bd0c1d68a.

## Numbers the tests printed
- Checker region at 640 x 360: 477 pixels (typed expectation 477), mean T 0.5020 (expected 0.5020).

## Item 3b controls (run, not committed)
- Python test without its 3 lines (key present): FAIL, lists differ, `coverage-shadow-panes-sun` missing from the bench side.
- Python test with the lines and the key renamed away: FAIL the other way.
- C++ with the key renamed away and the insertion present: `CHECK(runner == bench)` FAIL (bench holds coverage-shadow-panes-sun, runner does not).
- C++ with the key and without the insertion: FAIL (runner holds coverage-shadow-panes-sun, bench does not).
- With both: PASS. Note: during control 1 my first restore left a duplicated comment line; found and removed before the commit (numstat verified 2/0).

## Deviations / decisions
- `f15_shadow_reference.prepare`: `tref.glass_table` refuses a snapshot without a transmissive material; for a snapshot with a BLEND material and no transmissive one, `glass = {}` is used (tools/f15_transmission_reference.py is protected by gate 18A1-RUNNER-MECHANICS-UNCHANGED and was not edited). One line of the existing import in f15_shadow_reference.py also changed (`read_pfm` added).
- `f15_shadow_fixtures.write_snapshot`: the opaque branch now writes `flags: 1 if double_sided else 0` and `opaque_base`; for every F15 caster this is the previous bytes (0.5, flags 0).
- Backend interface chosen where the brief left it open: `plan(rig, control)` returns `{"judge", "arms"}`; `RIGS[rig]` = `{"judge", "gate", "controls"}`; `now()` is the patched clock; `render_mask(snap, out)` is the patched mask render (the judge then reads `masks.npz` from `out`); control arm names `panes-corrupt-<x>`. The twin judge checks the mask cache against the gate's `panes-snap`, as the brief says.
- ulp control comparison is exact rational (`differing > 0.01 x pixels`).
- Fake renderer records argv without the program name.

## Not sure of
- tools/f16_blend_ray.py `judge_twin` `pane2_differs` compares the mean of the twin image over the pane-2 region with the pane-3 region (report only; brief gave no formula).
- tools/f15_shadow_reference.py `coverage_alpha` computes the bilinear blend in float32 like the f12 scalar code; Mitsuba `si.uv` on the PLY `s`,`t` worked (the 477-pixel region proves the uv path), mirrored pane included.

## Orchestrator's device commands as implemented
- Wrapper: `zsh tools/f16_blend_ray_check.sh BINARY OUTDIR RIG [--control NAME]`; through the runner: one `--only` per key of tools/f16_keys/18a.py.
- Stand-alone SHD-1: `python3 -I tools/f15_check.py --run --only coverage-shadow-panes-sun@rt --expect green`.
- Protected GPU process set (`tools/f16_gpu_process_set.json`) must gain the wrapper and the backend (orchestrator).

## Needs the GPU
Every capture, verdict and run time; the f15 arm's 128-frame capture under the 120 s run timeout (unmeasured); engine acceptance of the R10 forms (coverage-rt-apple9, tlas-opaque combined with overflow / apple9 / async / transients, `--transparency off`); whether the engine's blur stays inside the 0.03 m ring + half texel on the checker pane; the R8 half-subnormal limit of the twin; `opaque_alpha_tests` (published, not asserted).

## Rules broken
- I ran one `sleep 1` in the foreground while a ctest ran in the background (a no-op call while waiting). Nothing else; no GPU, no network, no redirections, no heredocs, no pipes.

## Ready output
```
f16_ticket_ready 18a1: GREEN at 2bd0c1d68a
```
(red: `f16_ticket_ready --red: recorded 2 failing tests at 3b386defb1`)
