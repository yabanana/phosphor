# HARV report, round 1 (F16 closure attempt 7, branch closure/a7-harv; local, never pushed; round 2 NOT started, no rebase)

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
- Open: round 2 (after the R7 and EXCL merges: rebase, rebuild, keys ras-blended-pane, transmission-test-rt, cost-glass-pane, ras-*).
