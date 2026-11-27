# Report brief 42b (decal temporal probe, runner side)

Status: written, ready script GREEN at 85542ab865 (`f16_ticket_ready 42b: GREEN at 85542ab865`; earlier `--red`: "recorded 1 failing tests at e0a50bb053").

## Steps and commits
- Step 0: all checks found their lines (decal-clip at decal_validation.cpp:53/:159/:219; DECAL_CORRUPT_STALE launch_options_f16.h:27 / .cpp:364; kDecalHistoryKeyDiagnostic decal_probe.h:40; history line engine_f16_decals.cpp:59; test_decal_probe.cpp:1000/:1007; pending:temporal:42 04.py:132; DecalStaleRows decal_probe.h:25/:35; `in.historyKey` decal_passes.cpp:157; clip tool anchors :59/:132/:155/:200/:246/:309). `git log -- tools/f16_clip_check.py` = 1a116510, e2e6f2e5 only.
- Step 1 red e0a50bb0: stub section (constants final, inert functions, no registration), stub 42.py, test, 42b.cmake. `--red` recorded.
- Step 2 bbee2daf: clip group, seed blocks, registration; 04's test lines 71-72 as the brief.
- Step 3 85542ab8: key module.
- Step 4: this report (commit after).

## Red failures (direct run of the new test at the red commit: 23 tests ran, most failed or errored; the two setUpClass errors too)
1. `test_the_rois_at_1280x720_and_160x90`: `AssertionError: {} != {'R_path': [384, 422, 510, 100], 'R_far': [...], 'R_wall': [...]}`
2. `test_the_registered_entries`: `AssertionError: Lists differ: [] != ['decal', 'decal-seeds-0', 'decal-seeds-1']`
3. `test_the_real_registry`: `KeyError: 'clip-decal'` (also `test_the_seed_count_parser`: `[16 x8] != [16, 16, 16, 32, 64, None, None, None]`)

## Green counts
- `test_f16_clip_decal.py`: 40 tests OK, 31.1 s (ctest 32.8 s). `test_f16_clip_check.py`: 22 tests OK.
- ctest of the 15 registry consumers (regex of step 3, incl. f16_clip_decal_python): 15/15 passed. No `keys_10` test exists on this base.

## Numbers the tests print
ROIs asserted as the brief: 1280x720 R_path [384,422,510,100], R_far [343,288,87,87], R_wall [455,222,377,94]; 160x90 [44,49,72,20], [45,38,7,7], [59,28,45,11]. All matched the brief's code as written. Synthetic expectations held (clean passes, stale fails R_path).

## Deviations / notes
- Step 2 commit: the key tests of the new test file were still red at that commit (they need the module of step 3); the Python tests were green only after step 3. Static / environment / run tests were green at step 2.
- The red stub's `decal_group` / `decal_seed_group` omitted the required `candidates` argument of `ClipGroup`, so the red run has TypeErrors there too (still red).
- Validity failures raise `f16_clip_check.CaptureFailed`; result reason reads `invalid run: CaptureFailed: <case: problem; ...>`.
- stop-control result also carries a `reason` ("outcome stop-control: ...") (the brief names none).
- Extra helper names in the clip section: `_decal_check_arguments`, `_decal_refuse_environment`, `_decal_camera`, `decal_project`, `decal_sphere_hit`, `decal_sphere_right_edge` (the brief's code).
- A clip with a missing frame (e.g. decal-custom with 23 frames) becomes invalid through the ValueError of `analyse_paths` (no explicit frame-count rule for it; brief names one only for the unlit case).

## Not sure about
- tools/f16_keys/42.py `case_problems`: applied to the unlit case too (decals present/effective/count 0/deferred 0 required, no allocation). If the engine's unlit (legacy lighting) run reports `decals.effective` false, the key will call the run invalid on the device. Brief item 3 (d) says so; untested against a real report.
- The fake report/log forms are those the brief cites; a real run was not possible.

## Orchestrator commands for the device run (as implemented; F16_CLIP_DECAL_SEEDS unset, N = 16; no PHOSPHOR_DIAGNOSTIC_* / PHOSPHOR_METALFX_* in the shell)
```
CLIP="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_clip_check.py"
$CLIP --only decal-seeds-0 --only decal-seeds-1 --only decal --out build/f16-check/clip-decal     # plan: 23 commands
$CLIP --run --only decal-seeds-0 --out build/f16-check/clip-decal --timeout 600
$CLIP --run --only decal-seeds-1 --out build/f16-check/clip-decal --timeout 600
$CLIP --run --only decal --out build/f16-check/clip-decal --timeout 600
$CLIP --evaluate --only decal --out build/f16-check/clip-decal
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --evaluate --only clip-decal --out build/f16-check
```
Battery pause and the disk stop rule (R8) before each `--run`.

## Needs the GPU
Every clip on the device (both arms, the controls, convergence at 16 / 32 / 64 seeds, the outcome); every process of an invocation staying under `--timeout` (R8); `gpu_allocations` on the device (R4); the engine's log line and report keys matching the cited forms on a real run; the ROI rectangles against a real capture (analytic sphere vs 128 x 64 mesh); the disk figures (R8, computed not measured).

## Ready script output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders
f16_ticket_ready 42b: GREEN at 85542ab865
```

Rules broken: none known.

The measurement (the A / B decision) is the orchestrator's device session.
