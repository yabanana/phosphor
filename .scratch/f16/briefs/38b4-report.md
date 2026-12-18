# 38b4 report (runner side of ticket 38b2): status `written` (ready script GREEN at 2ce7137d6d; not verified on a device)

## Commits (slot f16-slot-A, branch f16/38b4, base 5492568c)
- Step 0 (no commit): all four anchors found by text (`decal-features-restir-ref` decal_validation.cpp:52; `feature_binned_frames_total` bench_report.cpp:397; `LOBE-GUIDE check frame` lobe_guide_reference.cpp:258, direct_lighting_passes.cpp:370/374/378; `PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER` decal_sites.h:89). Also checked: lobe_guide_reference.cpp:257-265 (detail lines `\n  <m>`), direct_lighting_passes.cpp:393 `say(formatLobeGuideCheck(...))`, bench_report.cpp:376-397 (`material_binning_requested` inside `rendering`), log.h:19-22, decal_passes.cpp:99. No engine form missing; no line drift worth recording beyond the lines above.
- Step 1 red: 2e2956ef (amended from 5cbb47bc: my first edit dropped a space in the `SMALL_RIGS =` line, which the ready script reported as a scope problem; fixed and amended before the second `--red` run). `--red` recorded: "recorded 1 failing tests at 2e2956efb1" (the failing test is f16_decal_check_python; the ready script prints only the count). Before committing I ran two classes by hand: `test_the_unpatched_tables_are_the_briefs` failed with the 14 rigs missing from `backend.RIGS`, and the module-38b2 registry cases failed.
- Step 2 backend: 9e0e2088 (items 2-7).
- Step 3 key module: 2ce7137d (item 1, static cases). Registry consumers: ctest `-R "f16_(check|decal_check|...|reference_decal)_python"`: 11/11 passed.
- Step 4: ready script GREEN at 2ce7137d6d; this report.

## Deviations
- The red commit was amended (see above); the `--red` evidence is for the amended commit.
- `check_binning` takes `(runs, data)` as briefed; for `"binning"` rigs `judge` passes `spec["runs"]`. Binning counters are validated before any pair is judged, so a bad counter gives verdict 3 after all runs ran (not at the first run); tests assert accordingly.
- `lobe_guide_lines` returns tuples; in `summary["lobe_guide"]` they appear as JSON lists (index 5 = verdict).
- `report_check` publishes a `rendering` dict with the four keys per run.
- Test helpers beyond the brief: `exact_all_rows`, `ASYNC_FLAG`/`TRANSIENTS_FLAG` constants and a few extra cases (usage for `binning-no-marker`, commands carry the new options, identity rigs met, `lobe_guide == {}` on other rigs).

## Not sure of
- tools/f16_decal_check.py `lobe_guide_lines`: a line starting with the prefix inside stderr text interleaved mid-line would not match; the engine prints via printf on its own line.
- Item 9's "rendering without object" case also covers a non-integer counter (string "128").

## Engine forms: none could not be found by text.

## Needs the GPU
Every key on a real build and its verdict; each control failing for its reason; the 270 s budget of the 10-run rigs (R mode with the exact module, cold compiles of `phx_exact_decal::*` under `--pipeline-sync` until the targeted archive update) and of the 4- and 6-run `features-binned*` / `exact-all-guides*` rigs; the lobe-guide line count (two checks, cited at engine.cpp:1779, not run); that `binning-no-marker` changes the R-mode HDR (cited in R7, not run); that native and Apple9 guides of the feature rig are byte-identical; that `exact-all` leaves the four guides byte-identical.

## What I ran
Only the uv test line (full file and class subsets), the ctest line of step 3, and the ready script (`--red` twice incl. the scope-failed first one, then the green run). No GPU process, no renderer binary, no heredoc, no cp/mv/rm. One `git commit --amend --no-edit` on my own red commit.

## Ready-script output
```
f16_ticket_ready 38b4: GREEN at 2ce7137d6d
(lint, tidy, build f16-writer and f16-writer-asan, ctest release, ctest asan, shaders)
```
