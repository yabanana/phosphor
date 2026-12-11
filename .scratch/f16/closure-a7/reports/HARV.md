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
- Round 2 (coordinator): hold=sheen (23 pipelines, MATERIAL_FEATURES 100) is NOT harvested.  100 is outside material_class_plan.json (ctest
  f15_material_class_archive would fail; `harv-r2/exclusions-class-plan.all.txt`).  Its 23 archive-ON misses exist only in R7's harvest runs and
  nothing judges them: the manifest's 46c.R7-a7r7-hold-sheen* steps (46c.json) run under shader validation with --no-pipeline-archive (decision D1:
  .scratch/f16/closure-a7/r7-rigs.sh:84-90 and :113-127, tools/f16_battery.py:183 + :2148-2153), where Metal rejects archive lookups, so no miss
  line exists; the archive-ON 46c.R7-a7r7-o7-sheen* steps (r7-o7-hold.sh:64) judge only `gpu_allocations` of the measured frames and the apply
  frame (:36-45), their warm-up of 930 covers the cold compile of the out-of-archive union (:5-11); no f16_check key capture and no non-diag
  corpus folder runs sheen (tools/run_checked.py:172, tools/f16_corpus.py:1739-1740 read misses only there).
- Round 2c (coordinator, 2026-12-11): hold=tt (R7's hold=tt scenario: 16 pipelines, MATERIAL_FEATURES 96 / 511, TRANSPARENCY 26=1; inside the class plan,
  harvestable) is NOT harvested either, for row 10: with them the floor margin was 1.65 MB (last offset 3,798,347,344 on 4a4bf83a), R7's gpu_types.h +3 alone had
  moved it by 2.1 MB and any triage fix of attempt 7 could break row 10 (hold=tt: +3.29 MB native measured A vs B on 6ced72eb; dropping it from the rebased 2538 script
  moved the final tree by -4.68 MB native and -26.6 MB on the floor last offset).  `harv-r2/drop-hold-tt.patch` (own commit
  0530af66) turns the 2538 script into the judged-only 2522 one (the BLEND pair of ras-blended-pane stays).  UNJUDGED, nothing reads these 16 archive-ON misses:
  the manifest's hold-tt* steps (46c.R7-a7r7-hold-tt*) run under shader validation with --no-pipeline-archive (decision D1: .scratch/f16/closure-a7/r7-rigs.sh:84-90
  and :113-127, tools/f16_battery.py:184 SHADER_VALIDATION_FLAGS + :2148-2161), where Metal rejects archive lookups: no miss line; the archive-ON o7-tt* steps
  (r7-o7-hold.sh:64) judge only `gpu_allocations` of the measured frames, the apply frame and EXIT 0 (:36-45), and their warm-up of 930 (:3-11) covers the cold
  compile of the out-of-archive union; no f16_check key capture (tools/run_checked.py:172, tools/f16_check.py:426-439) and no non-diag corpus folder
  (tools/f16_corpus.py:1739-1740) runs tt.  O7 without tt in the archive: the three tt rigs once more, `harv-r2/o7.out`: o7-tt MET (applied frame 31, allocations 0),
  o7-tt-delay MET (applied 330, 0), o7-tt-control FAILS-AS-REQUIRED (applied 331, allocations 6).  Earlier MET evidence: R7's `r7-o7-hold.sh` (warm-up 930)
  12/12 MET and the cold-latency rigs (`--debug-pipeline-delay 300`) 3/3 MET with the warm-up-120 controls 3/3 FAIL as required (reports/R7.md:297-298), and the same
  three rigs with tt archived (`harv-r2/o7-with-tt.out`: MET / MET / FAILS-AS-REQUIRED).  The 16 misses stay in R7's harvest run (plan run007, extra `r7-tt`).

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

## Round 2 (final: judged-only script, 2522 descriptors, merged with phase/f16 53208da3; evidence `.scratch/f16/closure-a7/harv-r2/`, work folder W2 = `build/f16-harvest-a7.noindex/r2/`)

History: round 2 first delivered 2538 (BLEND pair + R7's hold=tt; d8ac57eb / 50be54d0).  Round 2c (coordinator): row 10's 1.65 MB floor margin was too fragile, so the UNJUDGED hold=tt block
is dropped (D16 record above).  phase/f16 53208da3 was merged (6ad0b381: R7's ras-volume-toggle@deferral fix, WP D1's script changes), `drop-hold-tt.patch` applied as its own commit (0530af66,
byte-equal to the judged-only candidate, `jq -S` fixed point), build/release and build/archive-floor rebuilt, everything below re-run on that tree.

Result: shaders/pipelines.mtl4-json 2520 -> **2522** descriptors (compute 1616, mesh 182, render 630, tile 94) = round 1 + the BLEND lit pair of ras-blended-pane (`transparency_lit_fs{22=32,25=1,28=9}`
mesh + render; judged by the key-capture rule in 8 keys).  Discovery and harvest ran on 6ced72eb; R7's raws were not reused (all 8 plan runs regenerated with R7's command lines, `extra-cmds-r2.json`).
`material_class_archive.py check` rc 0 (53/64).
**Row 10 (`budget.txt`)**: native archive 536,065,472 B; floor fat archive last offset **3,771,770,672 < 3.8e9, margin 28,229,328 B (~4.0 MB native)**, floor slices total 4,308,384,272 B
(2538 script on 4a4bf83a: native 540,746,416, last offset 3,798,347,344, margin 1,652,656 B; `budget-2538.txt`, `floor-B-4a4bf83a-metrics.txt`).  metal-tt in build.ninja == xcrun (YnzMSl);
the substituted scripts of both builds equal the committed one apart from the library path.

Which misses are JUDGED (code; `judged-analysis.txt` has the table)
- A miss is RED only where the archive is loaded and a judge reads the log: tools/run_checked.py:172 (its error regex matches "Failed with error:" of the miss line) for every f16_check key
  capture (tools/f16_check.py:434-439; only the burst line is allowed, :426-432); non-diag corpus folders at tools/f16_corpus.py:1739-1740 (is_diag :343 / :1731 skips diag-, a9-diag-, lg-, a9-lg-,
  st-; c3-base and a9-base-c0, the frozen base binary, are not judged at all, :1281).
- Rows 18/19 carry --no-pipeline-archive (tools/f16_battery/rows.json:5-60, EXCL), row 22 and every --validate step VALIDATE_ARGS (tools/f16_check.py:420): no miss line.
- R7 (78 steps): the hold / drawn rigs, sheen and tt included, run under shader validation with --no-pipeline-archive (decision D1: r7-rigs.sh:84-90, :113-127, tools/f16_battery.py:184, :2148-2161);
  the archive-ON rigs (solo-ao, late-identity, late-control, the 18 r7-o7-hold.sh steps) are judged by exit codes, regexes, `gpu_allocations` and the apply frame only (r7_rig_verdict.py has no
  archive-miss rule; r7-o7-hold.sh:36-45, :64).  So the 23 + 16 misses of hold=sheen / hold=tt exist only in R7's harvest runs: UNJUDGED, not harvested (D16).
  The BLEND pair is judged by the capture rule (8 keys) but no manifest step runs those keys archive-ON today; harvested (~0 B).
- Judged corpus columns (46c.G43-43-run-a7 / -apple9-a7): c0 c1 c1x c2 c3 c4 and a9 = 13 folders, 105 logs, run on the new binary with the real baselines and the row-17 override image: 0 miss lines
  (`corpus-judged-final.out`; exit codes as in every earlier run: c3 / c1 / c2 rc 3 = single-column runs whose controls are NOT_RUN, c1x / a9 rc 1, c4 / c0 rc 0).  c3-base (9 models, the frozen base
  binary): 10 miss lines in 7 folders from that binary's own archive (light_cluster_shade_lobe 3, reflection_probe_only_lobe 7), not judged (tools/f16_corpus.py:1281): `c3-base-lines.txt`.

Discovery (archive ON, SDL background env): all 258 capture commands of the full plan (594 keys, 109 ras-*), 20 script keys, 18 extras (R7's 15 hold scenarios, transmission-test-rt, cost-glass-pane,
ras-blended-pane scene), round-1 corpus columns + c0..c4 + a9.  Pre-round-2 census (`verify-census-6ced72eb.txt`): pair 16 lines (8 keys), tt 16 + sheen 23 (unjudged), controls 5 + 14 + 4; everything
else 0 (244 captures, the 3 scene loads, 13 R7 scenarios).  R7's 78 "absent" descriptors are a semantic comparison; the archive lookup is function level, so only sheen and tt fail it.
NOT harvested: hold=sheen (23 pipelines, MATERIAL_FEATURES 100 outside the class plan) and hold=tt (16, row 10), both D16 records above; diag corpus folders (12 lines, is_diag, D16 functions); controls
(decals-corrupt 5, material-module fast 14, burst 4); D16 sets unchanged (534 + 101).  canon: forward_surface_tskip_vs joined UNREAD {22, 26} (source proof in the script; needed for the tt block only).

Verification (round 2c, build/release on the merged tree; `verify.out`, `verify-census.txt` by `harvest-a7-census-r2.py`, `verify.json`)
- 258 captures: 14 miss lines = controls (10 material-module fast, 4 burst); 18 extras: sheen 23 + tt 16 (the unjudged sets, as designed), pair 0; 20 script keys rc 0 (9 control lines: decals-corrupt 5,
  material-module 4), **ras-volume-toggle@deferral GREEN** (`script-keys-after.log`; it was RED on the earlier tree, `script-key-deferral-backend.log`).  Census disc-after: 0 judged FINDINGS.
- 8 plan runs: run000-005 (the pair) 0 misses; run006 (sheen) 23 and run007 (tt) 16 = the unjudged sets (run007 had 0 with tt archived).
- O7 rigs without tt in the archive: MET / MET / FAILS-AS-REQUIRED (`o7.out`; D16 record above).
- visual_check --update (8 benches pass) and archive_check (all scenarios pass; baseline vs reference 3 of 5760000 px, max delta 1, information): `visual-check.out`, `archive-check.out`.
- CPU: ctest -R 'pipeline|archive|filter_pipeline' 4/4, phosphor_tests 2098/2098 (1 skipped, corpus), `material_class_archive.py check` rc 0, `jq -S` fixed point.
- Negative control: not repeated (the pre-round-2 archive on 6ced72eb: 26 capture lines in 10 keys + tt 16 + sheen 23, `negative.out`; round 2c is the inverse for tt: the 16 lines return in run007 / r7-tt).
- c3 / c3-base inputs: override image `build/f16-defects/transmissiontest-rtoff/engine.png` from battery row 17.pre1/17.pre2 (tools/f16_battery.py:5305-5322, briefs/43.md:111, 46a.md:457), reproduced by
  `defects-image.zsh` (two byte-identical TransmissionTest RT-off captures), baselines and base binary of the main worktree (`build/f16-baseline`, `build/f16-base/phosphor`).
- Lock note: tools/f16_corpus.py takes /tmp/phosphor-gpu-verification.lock with its own non-blocking flock (tools/f15_corpus.py:89-99), so inside `heavy_lock.py --weight 2` it saw the GPU
  busy for 16 min (my own idle processes, no GPU child, stopped; nothing else ran); the batch was restarted with `--gpu-lock <private file>` (`corpus-judged-final.zsh`).
- Not re-run on the new binary: round-1 legacy / stack corpus columns (D16, unjudged) and the diag columns (skipped by decision, unjudged).

For the coordinator
- Row 10 has room again (28.2 MB floor, ~4.0 MB native): a gpu_types.h / shader edit of the triage no longer threatens it (R7's +3 moved the 2538 floor by 2.1 MB).
- hold=tt can come back (if it should be judged, or row 10 allows): `git revert 0530af66` restores the 2538 script of that tree (or harvest again from `process-all.log`).  hold=sheen cannot (class plan).
