# 20b1 report

Status: written (ready script GREEN at b86ab0bce1).

## Steps
- Step 0: no commit. Base 493a2c4e (`20b: merge ...` present); the five header lines of "Frozen by brief 20b" a. found exactly (transparency_validation.h:308, :310, :323-325); `kTransparencyLagCopy` at f16_names.h:33; clip tool anchors: decal header :340, registration :587, `if __name__` :590, `cases = case_table` :290 (none moved); test line 72 as in B2; f7_f8 lines :73/:119 (bench loop), :142, :167 as the brief; `fd` found only tests/f16/20b.cmake; no `blend_groups|BLEND_SCENARIO|BLEND_SEED` in tools. 20b report's "Frozen for 20b1" matches the brief.
- Step 1 red: dd3cf68a (test file, 20b1.cmake, real key module, B1 section with inert bodies and registration line). `--red` recorded 1 failing test (f16_clip_blend_python).
- Step 2: b86ab0bc (B1 real bodies, B2 line 72, B4 F7F8 entry + exit line). ctest line over 32 consumers: 100% passed (32). Plans printed `# clip-blend-orbit: active (ticket 20b, gate temporal)` and `NOT_EXECUTED: planned 2 cases of 1 clip groups`.
- Step 3: ready script GREEN at b86ab0bce1 (lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders). Report commit follows.

## Red failures (Python test, run before the red commit)
22 tests, 16 not passing (10 failures, 6 errors); d / e / f / j cases passed as B7 states. Three messages:
- `KeyError: 'blend-seeds-1'` (Commands.test_a_seed_block)
- `AssertionError: 0 != 10` (Commands.test_an_inherited_renderer_switch_is_refused_per_group)
- `AssertionError: {} != {'pane-a': [592, 280, 96, 202], 'pane-b': [733, 292, 75, 151]}` (Rois.test_the_rois_at_two_sizes)

## Green
22 tests OK in 49.2 s. All typed numbers matched on the first run: ROIs `pane-a` [592, 280, 96, 202], `pane-b` [733, 292, 75, 151]; 160x90 [76, 37, 8, 21] / [93, 38, 6, 16]; amplitude-6 control [547, 281, 186, 199]; synthetic lag ghosts within 5e-4 of 0.6347 (error-change) and 0.7393 (support). No retyped value.

## Deviations
- None of substance. The B1 section header was padded to 132 columns (the width of 42b's header, checked with rg). Test class `Judge` splits (g) into several test methods; `Key.test_the_module_text` holds the text checks of (f).
- In the red commit the helper functions (`blend_camera`, `blend_pane_mask`, `blend_largest_rectangle`, `_blend_rois`, env helpers) are inert too, as B7 says "every function".

## Not sure of
- tools/f16_clip_check.py `blend_groups`: dict insertion order is seeds-0..3, blend, blend-lag, then fog set (sorted by tests; no consumer depends on the order).
- tools/f16_keys/20b.py `evaluate_reserved_clip`: for `clip-blend-orbit/lag=1` the `reason` when the run is converged but the lag does not exceed the bound is the brief's text; when not converged it is the judge's not-converged reason.
- Engine citations used (all by text, none unconfirmed here; not re-verified in source this run beyond the brief): engine.cpp:1531, :673, :462; bench_report.cpp:221; pipeline_registry.cpp:24-30.

## Needs the GPU
- The clips on the device: converged-control self-test, candidate against the F13.6 thresholds on both ROIs, the lag clip and 04's delayed control exceeding the ghost bound, the fog group after 17; per-process time against the 120 s budget (7 % margin).
- The scripted orbit as rendered (the 2 px band covers sub-pixel camera differences from B1's model).
- The F8.7 pane entry: MetalFX temporal clips, reactive variants, the PSNR floor of temporal_thresholds.json; the forced-Apple9 60-frame run.

## Ready output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders
f16_ticket_ready 20b1: GREEN at b86ab0bce1
```

Rules: none broken.
