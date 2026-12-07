# WP HARV — pause notes (2026-12-07 ~09:05Z, owner pause)

Branch `closure/a7-harv` (base phase/f16 d8201e1e; R7 merged since at b5b1e31b, not rebased). Worktree
`/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-acbc0d0f5605c4171`. Work folder `build/f16-harvest-a7.noindex/` (W below).

## State of shaders/pipelines.mtl4-json (committed, round 1, battery runs only)
- Complete merge of the round-1 BATTERY runs (44 runs: capture keys, script keys, attempt-6 logs), NOT of the corpus-only runs.
- CPU-verified; GPU verification PARTIAL (see "Verification"). Not a closure deliverable until verify/negative/archive_check run.
- Counts: before 2830 (compute 1737, mesh 271, render 726, tile 96) -> now 2520 (1616, 181, 629, 94) = 2830 - 333 duplicates + 23 new.
- Row 10: native archive 531,856,112 -> 535,963,664 B; floor fat last offset 3,738,704,832 -> 3,770,257,328 (< 3.8e9, margin 29.7 MB).
  The full harvest (battery + corpus, 2569 descriptors) measured native 546,082,832 / floor last offset 3,837,297,392: OVER row 10.

## Miss inventory (r1)
- Scan: `W/r1/plan.json` = 149 runs, 595 (pipeline, function) entries; disc = current binary (`W/r1/disc`) + attempt-6 output.
- Harvested (23 new descriptors, list with sources: `harv-r1/harvested.txt`): fog-pane@csm-fog(+@fog-opaque-depth) transparency_lit_csm
  mesh+render 22=1; vc-unlit-blend(@alpha1, /alpha=0.5, @overflow-opaque) transparency_lit_fs_vc 22=1 mesh+render; lit-features
  forward_fs v7 22=1; lit-textured forward_fs v7 26=1, visibility_alpha_tt_fs mesh, visibility_resolve{21=0..3,26=1};
  dec-equal-features@unlit / decal-features-unlit-temporal (38b2:128) phx_exact::visibility_resolve{21=0..3,22=2} + forward_surface_fs
  22=2; decal-normal family phx_decal::{forward_di_receiver_guide_fs, forward_surface_lit_fs, material_lighting_guides,
  visibility_lit_resolve} 26=1,29=1 + forward_fs v1 26=1; decal-features-binned(@guides) phx_exact_decal::visibility_lit_resolve x2.
- NOT harvested, byte budget (49 descriptors, `harv-r1/corpus-only-not-harvested.txt`, runs `harv-r1/runs-left-out.txt`): f16_corpus
  legacy columns (G43b legacy lighting; lg-, a9-lg-, lg-vc-, lg-tt-, lg-sl-tt-, lg-ovf- folders; is_diag: misses not judged there).
  Native cost per group (split variants, +-0.6 MB metal-tt noise): DiffuseTransmission 22=129 +0.60 MB, IridescenceMetallic 22=16
  +1.23, IridescenceDielectric 22=17 +1.33, ClearCoat 22=2 +0.21, ClearCoat tt 26=1 +2.40, ClearCoat vc 27=1 +1.85; all +9.54 MB.
  Row 10 allows ~8.85 MB native growth over the pre script (~6.93x on the floor offset); after the battery set ~4.3 MB remain
  (also needed by round 2). Owner/orchestrator decision; no stale (unique) descriptor with proof found to free bytes.
- NOT harvested, class plan (101 pipelines, `harv-r1/exclusions-class-plan.txt`): TransmissionTest stack folders (lg-st-, st-) request
  MATERIAL_FEATURES 288 (LAYERS|TRANSMISSION), created by `--material-overrides` stack files; 288 is outside
  material_class_plan.json permutations and `tools/material_class_archive.py check` (ctest f15_material_class_archive) FAILS with it.
- Exclusions (scan, `harv-r1/exclusions.txt`, reason per line): other-binary trees (a6 markers pre-39/14a/35b/13b/09b, F15 base);
  archive_check c-partial/d-stale; --debug-decals-corrupt controls; --debug-material-module exact-all; Transparency burst;
  particle corrupt copies; imageblock probes.  --debug-transparency-corrupt captures WERE harvested: every new descriptor also comes
  from a non-control run.
- Dedup (count only, 0 bytes; `harv-r1/dedup-removed.txt`, one line per descriptor with its kept twin): 333 descriptors whose full
  label-independent identity (filter_pipeline_harvest.semantic_keys) equals an earlier one; 98 orphaned specialisations pruned.

## Verification done (binary build/release/phosphor with the committed script)
- CPU: ctest -R 'pipeline|archive|filter_pipeline' 4/4; phosphor_tests -tc='pipelines script*' 9/9; full phosphor_tests 2036/2036;
  material_class_archive check rc=0; writer fixed point (json.dumps == file).
- GPU (`W/r1/disc-after`): 18 capture keys 0 archive-miss lines; 18 script keys rc=0 with 9 miss lines, all in excluded controls
  (--debug-decals-corrupt, exact-all).  Corpus columns: STOPPED at the pause (lg-c0/lg-c1 partial, discard).

## What was running at the pause
- `harvest-a7-round.zsh r1 verify` (f16_corpus --run native columns): stopped cleanly (SIGTERM between two phosphor runs; no GPU
  process interrupted; GPU lock released).  Floor build finished (number above).  No process or lock of WP HARV is left.

## Next steps, round 1
1. Decide the corpus legacy set (all / per group / none) against row 10; to add groups: `zsh .scratch/f16/closure-a7/harvest-a7-round.zsh r1
   --runs-from 'REGEX' process` (`--runs-from ''` = every run), then `build budget` + floor build (commands at the end of the round script).
2. GPU: `zsh .scratch/f16/closure-a7/harvest-a7-round.zsh r1 verify negative` (verify reruns disc-after; negative = capture keys on
   `W/pre/phosphor-archive.pre.metallib`, misses expected).
3. `python3 -I tools/gpu_lock.py bash tools/visual_check.sh build/release W/reference --update`, then
   `python3 -I tools/gpu_lock.py bash tools/archive_check.sh build/release W/reference`.
4. Write `.scratch/f16/closure-a7/reports/HARV.md`, commit (F16.46, no WIP prefix).

## Next steps, round 2 (after R7 + EXCL merge into phase/f16)
1. Rebase closure/a7-harv on phase/f16; rebuild build/release (heavy lock); copy the new script to `W/r2/pipelines.before.mtl4-json`
   happens automatically in the process stage.
2. `zsh .scratch/f16/closure-a7/harvest-a7-round.zsh r2 --bin build/release/phosphor --keys "<ras-blended-pane keys> transmission-test-rt
   cost-glass-pane <ras-* keys>" disc scan harvest process build verify negative budget` (+ floor build).  Pre-archive for r2's negative
   stage: copy build/release/shaders/phosphor-archive.metallib before the process stage and pass `--pre-archive`.
3. Keep row 10 (<= 2876 descriptors, floor last offset < 3.8e9): ~4.3 MB native headroom after round 1's battery set.

## Evidence paths
- Raw harvests `W/r1/raw/run*.json` (149), logs `W/r1/logs/`, filtered per run `W/r1/kept/`, canon `W/r1/canon/` (copied to
  `harv-r1/canon/`), plan `W/r1/plan.json` (copied to `harv-r1/plan.json`), split variants and native sizes `W/r1/split/`.
- Pre-harvest archives: `W/pre/phosphor-archive.pre.metallib` (native), `W/pre/floor-archive.pre.metallib` (floor).
- Driver `.scratch/f16/closure-a7/harvest-a7.py`, round script `harvest-a7-round.zsh` (`--bin`, `--keys`, `--runs-from`, stages),
  canon `harvest-a7-canon.py` (+ vertex-colour twins in UNREAD).
