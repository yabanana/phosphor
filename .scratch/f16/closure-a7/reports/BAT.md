# WP BAT report (closure round, attempt 7)

**bat1** (`closure/a7-bat`, merged c291d24b): contract `.scratch/f16/closure-a7/patch-run-schema.md`; D1 (validated runs carry
`--no-pipeline-archive --pipeline-sync`, row 22 = 22.1 / .api / .sv, twins, backends pyramid / depth-copy); `patch-run`; 23.1 scope
(O7 shim, 119/119 a6 folders); speed directive (prebuild + marker reuse, patch slots s0/s1, binary-identity root move + step 0.8,
row-24 quiet gate 24.pre0). Device: SV batch 0 messages, twins 21/21 PASS, slot smoke EXIT 0. Wall-time table: commit c50df6e8.

**bat2** (`closure/a7-bat2`, merged bdfc0ad0): merge tool; BAT, G43, PAR5, STEPS, TINY integrated into 46c. **Merge command**
(repo root; re-runnable, writes nothing once applied): `python3 -I tools/f16_closure_merge.py` (fragments of
`.scratch/f16/closure-a7/steps/` -> 46c.md + 46c.json, applies every `supersedes`, runs check-manifest, exit 0 only with 0 problems);
`--check` exits 1 when 46c is stale or a supersession is pending.  A WP drops `<WP>.json` + `<WP>.md` into `steps/` (generators and
notes in `steps-notes/`); ids `<WP>.x` / `<ticket>.x` / `<stem>.x` -> `46c.<WP>-<prefix>-x`; `"supersedes"`: `<brief>.<id>`,
`gate:<brief>:<gid>`, `selector:<row>:<key>` (contract section 1).  Applied: 22.a8, 14a.d12, 43's gates and pages, PAR5's six keys.

**bat3** (`closure/a7-bat3` from phase/f16 bdfc0ad0).
(1) b8cd90e2, D1 refined (approved): an SV renderer run always carries `--no-pipeline-archive`, and `--pipeline-sync` unless the
command entry declares `"async": true` + one-line `"async_why"`.  check-manifest refuses async without an SV renderer run or with
`--pipeline-sync`, a `compare-files` side `step:<async id>`, an image under `{STEP of <row>.<async id>}`, an image judge (`cmp`,
`image_diff`, `*_compare.py`) in a text naming that folder, an async step comparing images.  STEPS' 23-169-run, 23b-136-run,
23b-136-check: API + shader validation again, async.  Device (a6 binary 6861463b, real executor, `tools/gpu_lock.py`): 23-169-run
PASS (deferred 4/120), 23b-136-run PASS (38/240), 23b-136-check PASS on r2 (60 DEPTHCOPY PASS; r1 = ENOSPC `Failed to write
final.dot`); `Metal GPU Validation Enabled`, 0 validation / [ERROR] lines.  Generators: `steps-notes/bat/gen_bat.py`, P2's genp2 (both
reproduce their files byte for byte).
(2) Merged closure/a7-steps2 (89da5ab5, cca557f2, a998fad0): STEPS2 (14 steps), the patch, three 20a void steps dropped, ids
`STEPS.<label>` (46c.STEPS-x).  Conflicts regenerated from the generators (async kept; P2 / STEPS reproduce the auto-merge byte for
byte); gen_s2.py and dry-run-results-steps2.md moved to `steps-notes/`; 14a.json `by` and markers.json texts follow the new ids.
(3) 46c.STEPS2-20a-gate is the single judge of reactive-pane-denoised: it supersedes gate 20A1-DENOISED and 20a1.a2; row 18's
exclusion names it (old reason kept after ` || `).  Merge tool: a patch-run embedding an f16-run may claim a selector; rewritten
members indent by their line (20a1.json's indented gates map had come out at the key's column).  f16-reference stays factory OFF.
(4) Found: the patch forced `CACHE BOOL ... FORCE`; the reused slot's CMakeCache.txt would keep the factory ON for every later patch
built there (option() keeps a cached value).  Patch now `set(PHOSPHOR_METALFX_DENOISED_FACTORY ON)` (shadows OFF, applies at root and
pre-09b-fix); f16_patch_build refuses a forced CACHE entry.  Dry run: the real `prebuild` (restricted to the root job) built the
denoised tree in slot s0 (slot cache stays OFF, the build carries the define); 46c.STEPS2-20a-rig then ran through the executor: .build
`cached`, PASS `gate met`, denoise_effective metalfx, 11 native frames, 1 factory request, no fallback.
Tests (failing first): reader async x2 (fail on bdfc0ad0), merge patch-run selector + indented gate, closure forced-CACHE refusal;
negative control on the real 46c (an image cmp / `f16_lit_compare.py` added to 23-169-judge: refused).  Suites: battery 161, reader 67,
manifest 21 / b 24 / c 9 / d 8, closure 19, backend 12, merge 18, band 61, quiet_gate 19, activation_alloc 21 and the other WPs' tools: OK
(particles_reference needs the ctest binary, as before).  46c 180 steps; check-manifest 1404 steps, 0 problems; merge --check clean.
bat4: async SV twins BAT.sv-async-{37-c1,38b1-d1,41-e} (no --pipeline-sync, `async: true`; judge: exit, SV enabled, 0 validation lines, DECALS PASS >= 1 /
`(draws 0)`). Dry run on a6 binary with a7 tools: 3 PASS (37 with --frames 2048: a first run on a loaded machine stayed deferred 68 frames). 46c 202, check-manifest 1426, 0 problems.
