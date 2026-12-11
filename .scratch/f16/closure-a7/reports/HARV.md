# HARV report (F16 closure attempt 7, branch closure/a7-harv; local, never pushed)

## Round 1 (merged into phase/f16 as b11e4452)

Round 1 = the battery set only: shaders/pipelines.mtl4-json merges the 44 battery / script-key / attempt-6 runs (23 new descriptors, 333
twins deduplicated).  Lists and logs in `.scratch/f16/closure-a7/harv-r1/`; work folder `build/f16-harvest-a7.noindex/r1/` (W).

## Decision D16 (coordinator): corpus-only legacy descriptors and stack-288 pipelines are NOT harvested
| group (f16_corpus legacy columns) | descriptors | native cost |
| DiffuseTransmission 22=129 / IridescenceMetallic 22=16 / IridescenceDielectric 22=17 | 8 / 8 / 8 | +0.60 / +1.23 / +1.33 MB |
| ClearCoat 22=2 / ClearCoat tt 22=2,26=1 / ClearCoat vc 22=2,27=1 | 3 / 11 / 11 | +0.21 / +2.40 / +1.85 MB |
| total (corpus-only-not-harvested.txt) | 49 | +9.54 MB (+-0.6 MB metal-tt noise per group) |
Full harvest measured: 2569 descriptors, native 546,082,832, floor last offset 3,837,297,392 > 3.8e9 (row 10), no round-2 headroom.  Stack
folders (lg-st-, st-): 101 pipelines with MATERIAL_FEATURES 288, outside material_class_plan.json; `f15_material_class_archive` fails with
them (exclusions-class-plan.txt).  Supersedes plan.md freeze item 6b "add the gate's legacy folders to the archive-ON run".  CPU dry process
of every plan run against the COMMITTED script (`harv-r1/dry-process-committed-script.log`): 2520 -> 2568 (+48) + 101 class-plan drops (the
49th list entry, forward_surface_fs{22=2,25=1} + tskip_vs, is covered by the archived fs specialisation).
Premise check (code), CONFIRMED, nothing stops: archive misses of exactly these folders are not judged.
- tools/f16_corpus.py:343-346 `is_diag`: prefixes diag-, a9-diag-, lg-, a9-lg-, st- (lg- covers lg-vc-, lg-tt-, lg-sl-tt-, lg-ovf-, lg-st-).
- tools/f16_corpus.py:1724-1732 `folder_checks`: after process and fallback-draws, `if is_diag(folder): return found`; the only judges of
  error lines (1737-1738) and `archive_misses` (1739-1740) are below it; no other consumer in tools/ (records only, 904-910).
- All 63 FOLDERS of the columns legacy, stack, legacy-ovf, legacy-vc, legacy-layers (native + Apple9) are is_diag (checked in code);
  tools/test_f16_corpus.py:562-565 pins legacy / stack / legacy-ovf.  `process` ok = exit code + EXIT marker + png only (928).
- Evidence: all 107 pre-harvest legacy runs logged misses, process ok, fallback_draws 0, 0 [ERROR] lines.

## Budget (committed script, battery set; row 10)
Descriptors 2520 (compute 1616, mesh 181, render 629, tile 94) <= 2876 (was 2830).  Native archive 535,963,664 B (was 531,856,112).
Floor fat archive last offset 3,770,257,328 < 3.8e9 (was 3,738,704,832; margin 29.7 MB = ~4.3 MB native for round 2).  `jq -S` fixed point.
build/release and build/archive-floor archives were built from the committed script (substituted scripts JSON-identical).

## GPU verification (build/release/phosphor, archive ON; census `harv-r1/verify-census.txt` by `harvest-a7-census.py`)
- Capture keys (18): 0 miss lines.  Script keys (18): rc 0, 9 miss lines = documented controls (5 --debug-decals-corrupt, 4
  --debug-material-module).  Pre-harvest the same keys logged 209 (script keys, 53 logs) + 48 (captures).
- All 149 plan runs: 631 residual miss lines in 93 runs, ALL in D16 sets (530 legacy columns, 101 stack folders), functions all in the two
  D16 lists, 0 FINDINGS.  Per-run cross-check with the CPU dry process: 93 runs lack descriptors, 93 log misses, 0 disagree.  Corpus miss
  lines 813 -> 635.  Exit 1 in 21 runs by design: 15 lg-ovf- (expect_exit 1), 6 --debug-meshlets-corrupt controls.
- Negative (capture keys on W/pre/phosphor-archive.pre.metallib): 48 miss lines in 13 of 18 keys (visibility_resolve 24, Forward v6 8,
  visibility_alpha_tt_fs 6, transparency_lit_fs_vc 6, transparency_lit_csm_fs 4); the 5 other keys do not use the harvested pipelines.
  The control can fail; the same keys have 0 after the harvest.
- visual_check --update (W/reference): 8 benches pass.  archive_check: all scenarios pass (full 18/18 hits; b-foreign-arch and e-missing 18
  unavailable; c-partial-nodbg 0 misses; c-partial-dbg 4 misses = 4 dropped descriptors; d-stale 2 misses = 2 forward pipelines; a SKIP, no
  CI_ARCHIVE): the scenario misses are what they are designed to report.  Baseline vs reference 3 of 5760000 px, max delta 1 (information).

## CPU checks (final state) and notes
ctest -R 'pipeline|archive|filter_pipeline' 4/4; phosphor_tests 2036/2036; `material_class_archive.py check` rc 0 (53 of 64 permutations).
- Owner request (SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0): the verify stage had finished before the message; the negative
  stage was stopped between two phosphor runs and rerun with the env, then visual_check and archive_check.  Front app stayed Google
  Chrome during a run.  No pixel result changed.
- metal-tt: no build ran in this round (no finding); build.ninja still has the stale path (QLDA3C, xcrun now YnzMSl): re-run
  `cmake -S . -B <builddir>` under the heavy lock for build/release and build/archive-floor BEFORE round 2's build stage.
- Open at the time: round 2 (below).

## Round 2 (base phase/f16 6ced72eb, fast-forward so the history stays linear; evidence `.scratch/f16/closure-a7/harv-r2/`, work folder W2 = `build/f16-harvest-a7.noindex/r2/`)

Result: shaders/pipelines.mtl4-json 2520 -> **2538** descriptors (compute 1622, mesh 182, render 638, tile 96) = the BLEND lit pair of ras-blended-pane
(`transparency_lit_fs{22=32,25=1,28=9}` mesh + render, 2) + the hold=tt set of R7 (16).  Native archive 539,952,752 B (2520: 536,720,208; the pair
alone 536,662,032, ~0; hold=tt +3,290,720).  **Floor fat archive last offset 3,796,251,056 < 3.8e9** (2520: 3,772,775,344): margin only 3.75 MB
(~0.54 MB native), so a further round has NO row-10 room.  `budget.txt`.  `jq -S` fixed point; `material_class_archive.py check` rc 0 (53 of 64).
Setup: `cmake -S . -B` re-run for build/release and build/archive-floor (build.ninja metal-tt == `xcrun -sdk macosx -f metal-tt`, YnzMSl);
build/release rebuilt (rc 0).  R7's raws were NOT reused: my harvest stage regenerated all 8 plan runs on this binary (same R7 command lines, `extra-cmds-r2.json`).

Which misses are JUDGED (code; `judged-analysis.txt` has the full table)
- A miss is RED only where the archive is loaded and a judge reads the log: tools/run_checked.py:172 (the error regex matches "Failed with error:" of the
  miss line) for every f16_check key capture (tools/f16_check.py:434-439; only the burst line is allowed, :426-432); non-diag corpus folders at
  tools/f16_corpus.py:1739-1740 (is_diag, :343 and :1731, skips lg-, a9-lg-, st-, diag-, a9-diag-).  Rows 18/19 carry --no-pipeline-archive
  (tools/f16_battery/rows.json:5-60, EXCL decision 2), row 22 and every --validate step VALIDATE_ARGS (tools/f16_check.py:420): no miss line there.
- R7 steps (46c.R7-a7r7-*, 34): the hold rigs run under VAL (API + shader validation, r7-rigs.sh:85, archive unavailable), only solo-ao uses the
  archive (:87, :115) and logs 0 misses.  hold=sheen / hold=tt / nb-glass / drawn-* are not manifest steps: their 23 + 16 misses are UNJUDGED.
- ras-blended-pane BLEND pair: judged by the capture rule (8 keys, 16 lines), but no manifest step runs these keys archive-ON today (25b.b, 26a1.c2 validate;
  rows 18/19 and 27.g3/27b.h3/27c.h1/28.i3/46c.MARK-a7m-* --no-pipeline-archive); harvested anyway (cost ~0).  EXCL: tools only, no new specialisation.
- Judged corpus (46c.G43-43-run-a7/-apple9-a7): folders c0 c1 c1x c2 c3 c4 a9 (13 folders, 100 logs) run on the new archive: 0 miss lines.

Discovery (archive ON, SDL background env, front app stayed Google Chrome): all 258 capture commands of the full plan (594 keys, 109 ras-*), 20 script keys, 18
extras (R7's 15 hold scenarios, transmission-test-rt, cost-glass-pane, ras-blended-pane scene), corpus columns of round 1 + c0..c4 + a9.
Pre-round-2 census: 16 judged-by-rule lines (the pair, 8 keys), tt 16 + sheen 23 (unjudged), controls 5 + 14 + 4; transmission-test-rt, cost-glass-pane, the
scene load and the other 13 R7 scenarios 0, the other 244 captures 0.  R7's 78 absent descriptors are a semantic-identity comparison; the lookup is
function level, so only sheen and tt fail it on this binary (the rest are never missed).
NOT harvested: hold=sheen (23 pipelines, MATERIAL_FEATURES 100 is outside material_class_plan.json: `f15_material_class_archive` would fail; needs a
class-plan decision, `exclusions-class-plan.all.txt`); diag corpus folders (12 lines in 6 logs, ClearCoat / Iridescence transparency_lit_fs, is_diag so
unjudged, the D16 functions; no row-10 room); controls (decals-corrupt 5, material-module fast 14, burst 4) as in round 1; D16 sets unchanged (534 + 101).
canon: forward_surface_tskip_vs joined UNREAD {22, 26} (source proof in `harvest-a7-canon.py`; the lookup of hold=tt proves the label).

Verification (`verify-census.txt`, `harvest-a7-census-r2.py`): after the harvest 0 judged FINDINGS.  Captures 258: 14 lines (10 --debug-material-module fast,
4 burst); script keys: rc 1 = ras-volume-toggle@deferral (below), misses = the same documented controls; extras: sheen 23 only (tt 0, pair 0); plan runs 8: 7 at 0 misses, run006 sheen 23.  Negative (pre-round-2
archive, `--pre-archive`, 135 keys + extras): 26 lines in 10 keys (pair 16 + fast 10) + tt 16 + sheen 23: the control can fail, the same runs pass after.
visual_check --update: 8 benches pass; archive_check: all scenarios pass (full 18/18 hits; baseline vs reference 3 of 5760000 px, max delta 1).
CPU: ctest -R 'pipeline|archive|filter_pipeline' 4/4; phosphor_tests 2090/2090; class check rc 0.

For the coordinator
- **Script key `ras-volume-toggle@deferral` is RED on 6ced72eb with both archives** (`script-key-deferral-backend.log`): (a) `TRANSPARENCY-ROUTE-HOLD edits 1 ...` (src/app/engine_f16_oit.cpp:129,
  R7 5eb1d0b9) is not in tools/testdata/metal_log_allowlist.txt (it has TRANSPARENCY-GATE / -ACTIVATION), tools/f16_check.py:749 reads it as an unexpected message;
  (b) "the deferral was not exercised: opaque_depth_deferred_frames_total 0, deferred_draws 1".  Not an archive effect; not fixed here.
- phase/f16 is now 8b45d939 (R7 final review: scene_store, gpu_types.h +3, no shader or pipeline change).  After merging, re-run the 8 plan runs (2 min):
  `harvest-a7.py r2 verify build/release/phosphor --tag after`.
- This checkout lacks build/f16-baseline and build/f16-defects: the corpus columns used the main worktree's baselines, the c3 override image was a stand-in
  (its 4 models rendered, 0 misses; the process was stopped between runs while another agent held the GPU lane for >25 min, so c3-base and both diag columns did not finish).
