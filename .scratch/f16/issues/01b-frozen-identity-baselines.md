# 01b: Frozen native and forced-Apple9 identity baselines of main 06750122
Roadmap: method (F16.1–F16.4)   Blocked by: 01a — `tools/gpu_lock.py`, `tools/f16_exact.sh`, `tools/f16_apple9.sh`, `tools/f16_corpus_freeze.sh` run every step below   Blocks: 02, 03, 04, 06, 07, 08, 09a, 09b, 10, 11, 12, 13a, 13b, 14a, 14b, 15a, 15b, 16, 17, 18a, 18b, 19, 20a, 20b, 22, 23, 23b, 24, 25b, 26, 26b, 27, 27b, 28, 29, 31a, 33b, 35a, 35b, 37, 38a, 38b1, 38b2, 38c, 39, 40, 41, 43, 44a, 44b, 44c, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: done (2026-11-23) — every step reproduces the F15 record (record below; step 6 after the reference-clip fix of residue
W3-R14) and `build/f16-baseline/MANIFEST.sha256` verifies. Split from ticket 01 (directive R6): the baselines half. Measured cost: far
above the ≈ 5 h estimate, which assumed reused references: `f15_check` alone took 6 h 21 min (23 min of captures, the rest 590 serial
Mitsuba renders without a cache, 1-4 of 18 CPUs); the F13/F14 corpus 2 h 43 min per run, run twice (W3-R14). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): baselines used as the identity reference by the battery: row 4 0 px x4 against `build/reference-f16-base` (attempt 6); rows 7-17 attempt 5 (carried): row 7 5 / 5 PFMs byte-identical to the exact baselines, row 8 `f15_check` states equal to 01b plus the two F16-added keys `coverage-shadow-panes-sun@rt` / `@csm`, row 9 F13 / F14 states equal, row 11 six F15 scenarios native vs forced Apple9 0 px (exactness and visual_check PASS), row 17 `C0-IDENTITY` 24 / 24; verified on M5 for its gates

Objective: a frozen clone of main 06750122 (`build/f16-base/`, sha256 of phosphor, metallib and archive in
`build/f16-base/binaries.sha256`) and its artefacts, native and forced Apple9 (directive N2), against which every later ticket states
"0 px", "0 ULP" or "state unchanged"; every step reproduces the F15 record (`docs/F15_HANDOFF.md:284-305`) or is reported as a
difference of main.

Contracts touched (no file under `src/`, `shaders/`, `cmake/` changes): outputs only, under `build/f16-base/`, `build/f16-baseline/`,
`build/reference-f16-base/`, `build/reference-f16-base-apple9/`; one manifest `build/f16-baseline/MANIFEST.json` (sha256 of every output
file, the commit, the binary hashes, the corpus hashes checked against `tools/khronos_corpus.json`, the Sponza sha256). Consumers: tickets
02–46 (`Identity:` and forced-Apple9 lines), `tools/f16_check.py` (04: `--family apple9` compares against these), 43 (corpus baseline),
46 (final battery).

F16 path matrix: meshlet, indexed overflow, `--rt on/off`, reconstruction, fog/atmosphere/clouds — every one of them is covered by the
captured suites as F15 left them (`visual_check` 8 benches, the five exactness cases, the corpus, `f15_check`, the F13/F14 corpus, the
three F15 overflow scripts through `f15_check`); forced Apple9 — this ticket captures the forced baselines (N2); mirrored instances,
runtime activation, partial render — N/A, no engine change; async-compute and graph-transients — `visual_check` references are compared
under both flags by later tickets (same references, the flags are 0 px on main); scenes without the feature — this ticket IS that
baseline (0 px by construction: `git diff --stat 06750122 -- src shaders cmake CMakeLists.txt` empty).

Reference: the F15 closure record (`docs/F15_HANDOFF.md:284-305`, battery on af1a2b5 = 06750122's code) for every step.

Gates (no decision-12 id: reproduction of a recorded state):
- [x] Every step below reproduces the F15 record; in particular the six forced-Apple9 scenarios at 0 px native vs apple9 with
      `--pipeline-sync`, 0 fallback draws, 0 validation lines (`build/a9-sync` of F15) — negative control: the same six without
      `--pipeline-sync` show fallback draws on the native side (the F15 battery limit, `docs/F15_HANDOFF.md:307-319`), proving the
      comparison is sensitive to compile timing.
- [x] Every forced-Apple9 record carries the effective family apple9 and 0 fallback draws, read per suite (OIT review m1): `f16_exact.sh`
      and `f16_apple9.sh` (six scenarios and corpus rig) from their per-case reports (`hardware.effective_capabilities`,
      `src/diagnostics/bench_report.cpp:290`; `pipelines.measured.fallbackDraws`) — `f16_exact.sh` writes `--report <OUTDIR>/<case>.json`
      per case since 01a (round 3); `visual_check` writes no report (`tools/visual_check.sh:46-47`), so its eight logs are read instead:
      the line `GPU family: physical …, effective apple9 (--force-family apple9 …)` (`src/app/engine.cpp:204-205`) and the `PIPELINES …
      fallbacks 0 (draws 0)` summary line — negative control: the `--force-family` flag removed from one `f16_exact.sh` case (local run,
      not kept) must give `effective_capabilities` = apple10 in its report, and the same removal on one `visual_check` bench must print
      `effective apple10` in its log.
- [x] The manifest verifies (`shasum -a 256 -c`) after the last step — negative control: one byte changed in a copy of one PFM fails it.

Identity: 0 px by construction (no engine source changed); resolve module N/A.
Determinism: the captures are bit-reproducible with `--fixed-timestep` and `--pipeline-sync` (F15 battery); the six forced-Apple9 runs
without `--pipeline-sync` are not (the control above).
Cost: no engine cost. About 5 h of GPU, dominated by the F13/F14 corpus (2 h 45 min in F15, `docs/F15_HANDOFF.md:280`), `f15_check`
(33 min of captures) and the forced-Apple9 set (≈ 25 min).
Commands (base binary only; every GPU command through `python3 tools/gpu_lock.py …` unless the tool takes the lock itself; battery:
`python3 tools/battery_pause.py --status` before each block and `--rest 120 --low 40 --high 60` between blocks; AC power, display on):
0. Frozen clone, from a separate worktree at 06750122: `cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build
   build/release -j 8`, copied to `build/f16-base/` with `shasum -a 256 phosphor shaders/phosphor.metallib
   shaders/phosphor-archive.metallib > build/f16-base/binaries.sha256` (≈ 15 min CPU).
1. `BENCH8_ARGS="--instances 100000" python3 tools/gpu_lock.py tools/visual_check.sh <base build dir> build/reference-f16-base --update`
   (Release; captures are comparable only in the same mode, CLAUDE.md F5 note), about 3 min.
2. `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/f16-base build/f16-baseline/exact`, about 2 min, API validation only; each
   case also writes `<case>.json` (01a's `--report`, read by the forced-Apple9 gate and by later absence checks). Cases
   (all with `--fixed-timestep --offscreen --no-ui --no-vsync --no-gpu-timing --render-path visibility --warmup 48 --frames 1 --capture
   X.png --capture-linear X.pfm`): `sponza-d2` = the D2 scene flags of 01a at `--resolution 1280x720 --day-length 64`; `cornell-restir` =
   `--bench 6 --rt on --shadows rt --lighting restir --gi ddgi --reflections rt --ao rtao --lighting-denoise custom --resolution 960x540`;
   `cornell-clustered-ssr` = `--bench 6 --rt on --lighting clustered --gi cache --reflections ssr --ao gtao --resolution 960x540`;
   `manylights-restir` = `--bench 5 --rt on --lighting restir --reflections probes --resolution 960x540`; `grid-sky` = `--bench 2
   --atmosphere on --fog on --clouds on --start-hour 15.5 --resolution 960x540` (the F15 cases, accepted by the launcher as they ran in F15).
3. Forced-Apple9 baselines (directive N2; every later forced-Apple9 identity compares against these, never against the native run where
   Apple9 changes presets — denoiser, ReSTIR, DDGI grid, fog):
   `EXTRA="--force-family apple9 --pipeline-sync" python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/f16-base build/f16-baseline/exact-apple9` (2 min);
   `EXTRA_ARGS="--force-family apple9 --pipeline-sync" BENCH8_ARGS="--instances 100000" python3 tools/gpu_lock.py tools/visual_check.sh <base build dir> build/reference-f16-base-apple9 --update` (3 min);
   `python3 tools/gpu_lock.py zsh tools/f16_apple9.sh build/f16-base/phosphor build/f16-baseline/apple9-f15` (the six F15 scenarios,
   native and apple9, ≈ 3 min) and `python3 tools/gpu_lock.py zsh tools/f16_apple9.sh build/f16-base/phosphor
   build/f16-baseline/corpus-apple9 --corpus <approved corpus copy>` (24 models, ≈ 10 min). The control: `tools/f16_apple9.sh` with
   `NO_SYNC=1` on the six scenarios (≈ 3 min).
4. `python3 -I tools/f15_corpus.py --run --binary build/f16-base/phosphor --corpus <approved corpus copy> --out build/f16-baseline/corpus`
   (24 models, about 10 min). The corpus is not downloaded again (owner batch I1): the existing copy is verified against the hashes of
   `tools/khronos_corpus.json` first.
5. `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --expect green
   --binary build/f16-base/phosphor --out build/f16-baseline/f15-check --reference-cache <F15 round-5 output>` (287 captures, 33 min of
   GPU). Expected exit 1 with exactly the F15 final state (RED only by `aniso-narrow-sun` and `combo-all-lobes-env`,
   `docs/F15_HANDOFF.md:302`); the per-key state table and every `engine.pfm` are the baseline.
6. F13/F14 corpus (review m8: written out), `zsh tools/f16_corpus_freeze.sh build/f16-base/phosphor build/f16-baseline/f13-f14` (01a),
   which runs, in this order:
   `python3 -I tools/f13_f14_check.py --binary build/f16-base/phosphor --out build/f16-baseline/f13-f14 --roi-config
   <CLIPS>/roi-config-d4-fallback.json` (plan, frozen manifest);
   `python3 -I tools/f13_reference_clip.py refs build/f16-baseline/f13-f14/frozen-manifest.json --case mirror-raw=<CLIPS>/mirror-k8/clip-k8
   … (the 18 `--case` arguments of `f15_corpus_closure.sh:12-16`: mirror, roughness, moving-light, disocclusion × raw / custom /
   rt8-control; metalfx-fallback; rough-emitter × raw / custom / rt8-control / ssr-custom; probe-box-t0, negative-f13-probe-parallax,
   probe-box-rt-capture; ao-cavity-gtao, ao-cavity-rtao) --out build/f16-baseline/f13-f14/refs.json`;
   `python3 -I tools/f13_f14_check.py --run --manifest build/f16-baseline/f13-f14/frozen-manifest.json --out build/f16-baseline/f13-f14
   --references build/f16-baseline/f13-f14/refs.json` (the tool holds the lock; exit 4 = busy, retried after 60 s). `<CLIPS>` = the
   main checkout's `build/f13-reference-clips-20261110` — WRONG (residue W3-R14): the F15 record (`docs/F15_HANDOFF.md:305`,
   `build/f15-corpus-r5`) used the MS-aware clips for mirror, roughness, moving-light, disocclusion, rough-emitter and probe-box;
   since c58f91ce the script takes those from `--clips-ms` (`<main>/build/f15-reference-clips-ms`). About 2 h 45 min;
   expected exit 0 with the F15 record (control 30 / 30, cross-check 2 / 2, full-rate-pair 17 / 17, functional 13 / 13,
   independent-clip 12 / 12, numerical 14 / 14, repeatability-pair 1 / 1); the per-case states are the baseline.
7. `python3 tools/gpu_lock.py tools/hitch_check.sh <base build dir>` and `python3 tools/gpu_lock.py tools/archive_check.sh <base build dir>
   build/reference-f16-base` (expected 0 hitches, 21 / 21 archive hits; about 10 min). `archive_check` runs from the tree that built the
   binary (`f16-base` worktree, `build/release`): on the frozen clone its d-stale step lacks `CMakeCache.txt` / `generated/` and would
   compile the shaders of the script's repo (residue W3-R13).
A step whose result differs from the F15 record is reported as a difference of main, not absorbed.
Timebox and fallback: one day of wall time; no fallback: a failed step is reproduced and explained first (CLAUDE.md rule 1).
Out of this ticket: the tools (01a); every F16 comparison against these baselines (02–46); the D2 numbers (01a).

## Round 1 changes (as ticket 01)

- Directive N2: forced-Apple9 baselines of 06750122 with `--pipeline-sync` (exactness, `visual_check`, the six F15 scenarios, the corpus
  rig) and the tool `tools/f16_apple9.sh`.
- Directive N17: this ticket blocks every capturing or measuring ticket.

## Round 2 changes

- Directive R6 / OIT review m8: split from 01 with its own status line; step 6 written out (`tools/f16_corpus_freeze.sh` of 01a and the
  three commands it runs); step 0 (the frozen clone) made explicit; the forced-Apple9 effective-family check and the manifest check
  added as gates with controls.
- Directive R19: the five exactness cases are the F15 command lines that ran on 06750122 (accepted by the launcher).

## Round 3 changes

- OIT review m1: the forced-Apple9 record gate is readable for every suite — `f16_exact.sh` cases write reports (01a adds `--report`),
  `f16_apple9.sh` already writes them, `visual_check` is read from its log (`GPU family: physical …, effective …`, `engine.cpp:204-205`, and
  the `PIPELINES` line); the negative control covers both forms.
- Directive S13: Blocks written out as the reverse of the Blocked-by lines (round-2 index; S6 adds no 01b edge).

## Record (2026-11-20 / 2026-11-23, binary fa22a359…, metallib 4518d6ea…, archive a1daadb4…)

Every comparison below is against the F15 round-5 artefacts in `.claude/worktrees/f15-plan-c38b51/build/` (byte comparisons with
`cmp`; control: two different exactness PFMs differ).
- Step 0: frozen clone `build/f16-base`, `binaries.sha256` verified; the `f16-base` worktree is at 06750122 with no tracked change and its
  `build/release` binaries are byte-identical to the clone.
- Step 1 (exactness, native and forced Apple9): 5 / 5 cases exit 0 both ways; the five native PFMs are byte-identical to
  `battery-r5/exact`; reports: native `effective_capabilities` apple10 (the flag-removed control), forced apple9, 0 fallback draws.
- Step 2 (`visual_check`, references): 8 / 8 benches, `build/reference-f16-base/bench1-8.png` byte-identical to `reference-f15-final`;
  forced Apple9: 8 logs `GPU family: physical apple10, effective apple9` and `fallbacks 0 (draws 0)`; control
  `visual-native-control-bench1.log` prints `effective apple10`.
- Step 3 (six F15 scenarios, `--pipeline-sync`): 6 / 6 at 0 px native vs apple9, 0 fallback draws, 0 validation lines; the 12 PNGs are
  byte-identical to F15 `a9-sync`; control without `--pipeline-sync`: native fallback draws 14-837 on all six, two scenarios differ
  (53 236 and 197 318 px). Corpus rig forced: 24 models apple9, 0 fallback draws, 0 validation lines.
- Step 4 (Khronos corpus, 8f49239 copy verified against `tools/khronos_corpus.json`, 152 files): 24 / 24 rendered, 0 misses; 23
  `engine.png` byte-identical to `battery-r5/corpus`, `TextureTransformMultiTest` differs in 14 339 px (max delta 100), exactly the
  post-battery normal-map fix recorded in `docs/F15_HANDOFF.md:348`.
- Step 5 (`f15_check`, CC0 sets from `f15-plan-c38b51/build/terrain-materials`): RED (exit 1) as recorded: 208 / 210 expectations met;
  only `aniso-narrow-sun` (max 0.0377 vs 3 %) and `combo-all-lobes-env` (sphere 2 mean 0.0512 vs 5 %) fail, the F15 values; every
  control discriminates; 12 gate failures are declared (10 negative-control keys, 2 ticket-18 keys); all 8 cc0 keys ran.
  References: no cache existed, all 590 Mitsuba renders recomputed (this run is the reference cache for later runs:
  `--reference-cache build/f16-baseline/f15-check`).
- Step 7: `hitch_check` 0 hitches, 21 / 21 archive hits, 0 render-thread compiles; `archive_check` all scenarios pass (W3-R13).
- Step 6 (F13/F14 corpus, `tools/f16_corpus_freeze.sh` of c58f91ce): first run against the pre-MS F13 clips independent-clip 8 / 12
  (W3-R14, reference defect; kept as the diagnostic `f13-f14-f13clips-2026-11-23`, the four failing cases pass against the MS-aware
  clips in `f13-f14-msprobe`). Rerun with the MS-aware clips (20:08-22:51): exit 0, control 30/30, cross-check 2/2, full-rate-pair
  17/17, functional 13/13, independent-clip 12/12, numerical 14/14, repeatability-pair 1/1, phase acceptance not claimed (as r5).
  Against `f15-corpus-r5`: the 89 `result.json` have the same fields with equal values (the only differences are output-folder paths
  in `lighting.volume_oracle` and `cross_check.twin`); `summary.json` equal in all 210 422 fields except `manifest_sha256`; the frozen
  plans differ only in `binary_sha256` and `created_utc` once output root and binary path are normalised; `refs.json` differs only in
  the clip location (the verified copy in the main checkout) and `manifest_sha256`.
- Manifest: `build/f16-baseline/MANIFEST.json` + `MANIFEST.sha256` (generator: the 01b session script, problems 0): 37 476 output files
  of `build/f16-base`, `build/f16-baseline`, `build/reference-f16-base`, `build/reference-f16-base-apple9` (the interrupted 2026-11-20
  `f15_check` listed, not hashed; the two step-6 diagnostic runs hashed and marked), 152 Khronos files (0 mismatches against
  `tools/khronos_corpus.json`), 73 Sponza files, 8 reference-clip inputs; binaries verified against `binaries.sha256` and the `f16-base`
  worktree (HEAD 06750122, no tracked change). `shasum -a 256 -c`: 37 709 / 37 709 OK; control: one bit flipped in a copy of
  `exact/cornell-clustered-ssr.pfm` fails (`FAILED`, exit 1), the baseline file stays OK.

