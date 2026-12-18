# Brief 41b report (status: written, ready script GREEN at 1cb9668c8e)

## Steps and commits
- Step 0 (no commit): base has 98bbf809 and 9be56d64; all engine anchors found by text (decal_validation.cpp orphan lines 75/394-395/702-704, decal_mask.cpp lines 206/211/274, engine_f16_decals.cpp 63-72/134/157, launch_options_f16.cpp 362-363, decal_scene.h 58/60, f16_names.h 20; dc `expected_count` 318, `NOT_APPLIED` 414, `run_problems` 447, `execute_run` 503; reference `decal_rig` 660, `decal_reference` 760, `# --- command line` 1222, textured branch 1258; overflow SCENES row 68).
- Step 1 red: 3877c6a1 (cmake, test, stubs); `--red` recorded 1 failing test (f16_decal_attach_python) at 3877c6a11f.
- Step 2 reference: 365d213c (order rigs, attached reference, validations (a)/(b), CLI branch, tests in test_f16_reference_decal.py).
- Step 3 shared edit + backend + wrapper + tests: 5287d2e3.
- Step 4 key module 41, SCENES rows, clip case, R10 test lines: 1cb9668c.
- Step 5 ready script GREEN (output below); this report committed after it.

## Red failures
1 failing ctest (f16_decal_attach_python): the test module failed with AttributeError on the stub (`RIGS`, `plan`, `decal_rig("order")`), 56-test file in later form; messages such as "module 'f16_decal_attach' has no attribute 'RIGS'".

## Green counts
test_f16_decal_attach.py 56 tests, test_f16_reference_decal.py 21 (+7 new), test_f16_clip_decal.py 40, test_f16_decal_check.py 83; step-4 consumer ctest 25/25 passed.

## Deviations
- Reference `decal_attached_validate` result has `validation_a` keys max_difference / frame / angle, `validation_b` max_distance / pixels as the brief names them, plus a top-level `ok`.
- `decal_reference` for `attached*` rigs and `decal_rig` for `order*` rigs are the only edits outside the new section (delimited `# ticket 41 (brief 41b)`), as the brief prescribes.
- Plan helper `plan(rig, control, outdir)` of the backend (orphan snap59 extras formed at run time from OUTDIR); `RIGS[rig]["modes"]` carries the U runs of the apple9 rig.
- dc: `run_problems` / `execute_run` signature lines changed only by the added keyword and delimiter comment.
- test_f16_reference_decal.py imports test_f16_decal_attach.py for the synthetic fixture (the fixture closed form is typed there).
- No rule of the brief was broken.

## Not sure
- tools/f16_decal_attach.py `rows_reasons` (aggregated reasons per category, first five frames listed).
- Order-footprint control uses `dc.judge_footprint(..., scale, control=True)` with validation (b) skipped, as dc's own control.
- orphan rigs run with timing on at rig level (all ten runs).

## Orchestrator's device commands
Per key of tools/f16_keys/41.py: `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green --out build/f16-check/t41 --only KEY`; then `--only dec-overflow/rig=decal-attached --only dec-overflow/rig=decal-order`; the clip invocation `--only decal` (eight GPU processes: stop rule 50.2 GB free, 39.8 GB left, plan 24 commands).

## Needs the GPU
Every key on the device, run times against the 270 s budget, the real engine logs/reports, the reference against real captures (validations (a), (b)), the real DEC-8 mask size against 500, DEC-6 on the two rigs, the clip case capture and disk use.

## Ready output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders
f16_ticket_ready 41b: GREEN at 1cb9668c8e
```
