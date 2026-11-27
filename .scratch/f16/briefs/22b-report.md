# Report 22b (runner side of ticket 22)

Status: written, ready script GREEN at a63e0ec040.

## Steps and commits
- Step 0: all anchors found by text (22 merged at 1e03a4e1; blend_gate.h, frame_trace.h, frozenLines() :422 / :833, engine_f16_oit.cpp :75 :280 :291 :301, engine.cpp :726 :1601 :2127 :2768, capture_command :1447, grep -Ev line 50, allowlist 21 lines). No drift. `22-report.md` "Frozen for brief 22b" agrees with the brief.
- Step 1 red, b6f1adc9: tests, 22b.cmake, 22.py (19 keys), stub backends exit 3, stub PNG module. `--red` recorded 2 failing tests (f16_activation_gate_python, f16_absence_python).
- Step 2, 89fedd06: f16_png.py, activation backend, allowlist lines + visual_check.sh alternatives. 50 tests green.
- Step 3, e4b3721d: absence backend, tiny-quad scene args. 27 tests green.
- Step 4, a63e0ec0: 04.py two rows (item 1), allowlist trailing-space repair. Consumer ctest (27 tests) green, doctest `F16 04*` green (20 cases).
- Step 5: this report.

## Red failures
Count 2 tests (every backend test, 77 cases inside them). Examples: stub backend exit 3 against expected verdict 0; `png.decode` NotImplementedError; registry rows still `self-check` / `absence`.

## Deviations
- D1 (test text of item 7 (e)): the brief says a `-[MTLDebug...] Metal Validation Error` line "fails" the overflow row. `f16_check.overflow_problems` (OVERFLOW_ERROR_SCAN, f16_check.py:428) classes those words as an INVALID run (3). The test therefore uses `-[MTLDebugComputeCommandEncoder ...] failed assertion` for the failed gate (exit 1) and a separate case with `Metal Validation Error` expecting 3.
- D2: gate-off control "opaque frames after T1 while no held flag" is counted over [T1, T2) only (published diagnostics, not judged).
- D3: sync-cold control reads only the log (no report / trace needed).
- D4 (tool trap): the Edit / Write tools strip trailing spaces, so commit 89fedd06 had the allowlist lines without them (and Write had also stripped `BLAS ` and `MESHLET `); `f16_collect_unit` then failed. Fixed in a63e0ec0 with marker edits; the file now differs from the base by exactly two appended lines (git diff --stat: 2 insertions). I did not run ctest between steps 2 and 4 for f16_collect_unit; no other commit was broken (ready ran at the final tip).
- Run folders: logs are `OUTDIR/<run>/engine.log` with the run named after its capture folder (seq, ref-*, twin-*); matrix rows use folders apple9, csm, temporal, atmosphere, rt, overflow, async, transients; the sync-cold control uses `hitch-cold`.
- Rule note: none broken beyond D4's transient red commit.

## Uncertain
- tools/f16_activation_gate.py `twin_reasons`: first differing frame searched in 16..47 only (as the brief's "frames 16..47 equal").
- tools/f16_absence.py `case_command`: `bench_scenario()` naming of `base-grid-sun` etc. relied on `capture_command` (tests exercise the real function: all four F15 names run).
- Allocation `always-present` control runs without capture options (brief ambiguous).

## Engine forms parsed (cited in code comments)
SWITCH `frame_trace.cpp:159-174`; trace CSV `:177-199`; flags `frame_trace.h:34-39`; gate / activation lines `blend_gate.h:66-86`; graph dump label `graph_dump.cpp:255-281`, names `f16_names.h:29-30`; self-check lines `async_compute_probe.cpp:170-172`, `graph_debug_passes.cpp:192-195`; activation script `f16_activation_check.sh:34-57`; exact cases `f16_exact.sh:33-41`; report keys `bench_report.cpp:221-280`, `pipeline_registry.cpp:35-60`.

## Orchestrator's device commands
Add `tools/f16_activation_gate.{sh,py}` and `tools/f16_absence.{sh,py}` to `tools/f16_gpu_process_set.json` first. Then the brief's final battery: `f16_check.py --run --expect green --only absence --only absence@exact --only absence@f15-sun --only absence@f15-rt --only absence@allocation --only absence@backdrop --only tiny-quad@memory --only activation-sequence@cold --only activation-sequence@declared ...` plus the hitch / matrix / acceptance keys; after the archive update `--only activation-sequence` and a second `activation-sequence@cold`; `f13_f14_check.py --run ...` then `f16_absence.py --f13-f14 NEW BASE OUT`; `f16_band.py run` with `tools/testdata/f16_tiny_quad_scene_args.txt`; `f16_exact.sh` native and forced Apple9 with `cmp`.

## Needs the GPU
Every key on the device (hitch numbers, cold windows, sequence images, matrix, absence on both binaries, PFM identity, memory deltas, R16 time estimates, `--capture-sequence` output per frame, owners serving skip pipelines, allocation equality on the warm-up-120 rows). Base binary `build/f16-base/phosphor`, Sponza of the main checkout and 01b's `build/f16-baseline/f13-f14` are read at run time.

## Ready output
f16_ticket_ready 22b: GREEN at a63e0ec040 (lint, tidy, build release + asan, ctest release, ctest asan, shaders syntax check).
