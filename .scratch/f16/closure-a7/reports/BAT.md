# WP BAT report (closure round, attempt 7)

**bat1** (`closure/a7-bat`, merged c291d24b): contract `.scratch/f16/closure-a7/patch-run-schema.md`; D1 (validated runs carry
`--no-pipeline-archive --pipeline-sync`, row 22 = 22.1 / .api / .sv, twins, backends pyramid / depth-copy); `patch-run`; 23.1 scope
(O7 shim, 119/119 a6 folders); speed directive (prebuild + marker reuse, patch slots s0/s1, binary-identity root move + step 0.8,
row-24 quiet gate 24.pre0). Device: SV batch 0 messages, twins 21/21 PASS, slot smoke EXIT 0. Wall-time table: commit c50df6e8.

**bat2** (`closure/a7-bat2`, merged bdfc0ad0): merge tool, integration of BAT, G43, PAR5, STEPS, TINY into 46c (169 steps).
**Merge command** (from the repo root; re-runnable, writes nothing when everything is applied):

    python3 -I tools/f16_closure_merge.py            # all fragments of .scratch/f16/closure-a7/steps/ -> 46c.md + 46c.json,
                                                      # applies every `supersedes`, runs check-manifest: exit 0 only with 0 problems
    python3 -I tools/f16_closure_merge.py --check     # exit 1 when 46c is stale or a supersession is pending

A later WP drops `<WP>.json` + `<WP>.md` into `steps/` (generators / notes go to `steps-notes/`).  Ids `<WP>.x`, `<ticket>.x` or
`<stem>.x` become `46c.<WP>-<prefix>-x`.  An entry that replaces an old one says so: `"supersedes": ["22.a8"]` (entry),
`["gate:43:43-RUN"]` (gates map; row 17 skips a superseded 43 gate), `["selector:18:<key>"]` (f16-run of row 18 naming the key:
rows.json exclusion, one judging entry).  `by` lists every claimer; layout and old `why` kept; `--check` = the RealTree test.
Applied: 22.a8 -> TINY-22-a8r; 14a.d12 -> four STEPS-a7s-14a-d12-*; gates 43-RUN / 43-APPLE9, 43.c1, 43.d, 43.g1-g3 -> G43-*;
PAR5-35a-p5k1 judges its six keys (18.1 excludes them).  BAT's 35a.d1 / d2 twins dropped (= PAR5's p5v1 / p5v2); markers at-13b /
pre-09b-fix added; f16_particles_reference.py lock class `none`.

**bat3** (`closure/a7-bat3` from phase/f16 bdfc0ad0): D1 refined by the orchestrator.  A shader-validated renderer run always
carries `--no-pipeline-archive`, and `--pipeline-sync` unless the command entry declares `"async": true` + `"async_why"` (one
line).  check-manifest refuses: async without a shader-validated renderer run, async with `--pipeline-sync`, a `compare-files` side
`step:<async id>`, an image (`.png/.pfm/.exr`) under `{STEP of <row>.<async id>}`, an image judge (`cmp`, `image_diff`,
`*_compare.py`) in a text naming that folder, an async step comparing images itself.  Contract: patch-run-schema.md section 1.
46c.STEPS-a7s-23-169-run, -23b-136-run, -23b-136-check: API + shader validation again, `async: true` (their judges read counts,
compile indices, graph dumps and DEPTHCOPY lines).  BAT generator now in `steps-notes/bat/gen_bat.py` (reproduces BAT.* byte for
byte); P2's generator writes into its own tree (reproduces P2.* byte for byte).
Device (a6 binary 6861463b, correctness only, steps through the real executor, each under `tools/gpu_lock.py`):
23-169-run PASS (deferred 4/120), 23b-136-run PASS (38/240), 23b-136-check PASS on r2 (60 DEPTHCOPY PASS, deferred 1/240; r1 hit
ENOSPC: `[ERROR] Failed to write final.dot`, no engine.log); each `Metal GPU Validation Enabled`, 0 validation / [ERROR] lines.
Tests: reader `test_shader_validation_without_sync_needs_async`, `test_an_async_step_is_never_image_compared` (both fail on
bdfc0ad0); negative control on the real 46c (an image cmp or `f16_lit_compare.py` added to 23-169-judge: refused; unchanged: 0).
Suites: battery 158, reader 67, manifest 21 / b 24 / c 9 / d 8, closure 18, backend 12, merge 16, band 61, quiet_gate 19,
activation_alloc 21, f16_check 74, corpus 112, particle_light 47, absence 27, costs 27, activation_gate 50: OK (particles_reference:
Exported needs the ctest binary, as in bat2).  check-manifest 1393 steps, 0 problems; merge --check up to date.
