# F16 plan — targeted review, round 4 (2026-11-19)
Base: commit 4612cbd3 (branch `phase/f16`, worktree `phase-f16`); engine code = main 06750122 (no engine change on the branch).
Scope: the blockers and majors of `reviews/round-3-oit.md`, `round-3-glass-particles.md`, `round-3-decals-closure.md`; tickets 04, 09b,
12, 13a, 13b, 15a, 15b, 18a, 18b, 20a, 20b, 22, 26, 26b, 35a, 35b, 38b2, 38c, 40, 41, 45, 46; decision 12 rows DEC-6…9, PR-1, PAR-5,
OVF-1, LIT-2; names checked in 02 / 03. Read-only: nothing built or run. Other review files were not read. Where a resolution rests on
a ticket outside the list (27b, 10, 25b, 00-index), only the cited lines were read to decide it.

## Round-3 blockers and majors: status

| item | status | evidence |
|---|---|---|
| OIT M1 — PR-1, DEC-7…9 in no runner table; 12 not gating PR-1 | RESOLVED | 04:165-169 (39 ids listed, count 39), 04:179 (PR-1 row, kind `pr-exact`, control `/no-far`), 04:199-201 (DEC-7/8/9 rows), 04:239-243 (id test with PR-1 `id-missing` copy); 12:103-109 (PR-1 verbatim, 0 ULP vs `f16_reference.py blend` over `/bg=1`, `cmp`; control `/no-far` changes the R channel of every pixel since the backdrop covers the screen), 12:79-85 (dyadic values exact in half / float32); 46:57, :95 (39 ids); decision 12:10, :84, :184-186 |
| OIT M2 — 13a lit check blind (no light, `direct` = 0) | RESOLVED | 04:133-148 (`/light=1`: point light (0, 1, −1.5), planes of half extent 2 m, 308 408 px, segment test, per-key `--rt on --shadows rt --lighting clustered`); 13a:60-68, :76-82 (control expected: plane z vs −3 m in `shadow-position`, `direct` 0 vs > 0, must fail on 100 % of the ROI). Launcher: signal 2 needs non-legacy lighting `src/core/launch_options.cpp:1406`, signal 4 a lighting producer `:1408`, RT lighting needs `--rt on` `:1371-1373`, env-0 rig not hit by `:1391` |
| OIT M3 — `--variant overflow` refused until 13b while 13a needs it | RESOLVED | 04:54-63 (switch implemented in 04, exit 1 accepted only with reason "overflow", `overflow_frames` = frames), 04:216-219 ("no refusal"); 13b:39-41 (adds only `ovf-pair`); 13a:149. Code: capacity 0 forces overflow `src/platform/metal/mesh_renderer.cpp:342`, reason "overflow" `src/renderer/meshlet_check.cpp:102-104`, `MESHLETS … FAIL` line `src/app/engine.cpp:1106-1107`, `overflow_frames` `src/diagnostics/bench_report.cpp:302` |
| OIT M4 — 20a / 18a forced-overflow checks without 13a / 13b edges | RESOLVED in the tickets (index copy stale, see new m6) | 20a:2 (13a, 13b with reason), 20a:45-47; 18a:2 (13a with reason; 13b argued unnecessary: alpha-0 rows are the identity), 18a:57-60, :117. `00-index.md` rows 42 / 45 and its appendix still carry the round-2 lines |
| OIT M5 — every-frame indexed fallback relies on an ICB reset in normal frames | RESOLVED | 13b:42-56 (second per-slot "Transparent ICB", second "Draw build" dispatch with gate word forced to 1, own buffers 4 / 6 / 7, allocated only when selected), 13b:110-116 (gate + control "bound to the meshlet gate ⇒ equals `/bg=1`"); code: `enabled = gate[0] != 0u` and reset `shaders/gpu_scene.metal:184-197`; 15a:2, :146-153, :180-183 (conditional on 13b, edge reason corrected); 09b:153-158; 03:67 (`--debug-transparency-indexed`) |
| OIT M6 — LIT-2 @csm self-shadow before 18b, no receiver bias | RESOLVED | 15b:2 (blocked by 18b, reason), 15b:10-24 (`csmSurfaceVisibility`: cascade by view depth, normal offset, slope bias, nearest tap — copied from `shaders/shadows.metal:396-403`, `:486`; `shadowDepthVisible` `src/renderer/shadow_math.h:29-31`), 15b:88-95 (margin); 18b:2 Blocks 15b. Residual risk on the reference side: new m5 |
| OIT M7 — 20b `lag` control argued from an ROI-removed displacement | RESOLVED | 20b:32-39 (two ping-ponged persistent targets), 20b:64-77 (pane A checker 17 px, orbit about the back wall, 4.6 px/frame, fixed rectangle ROIs), 20b:87-102 (expected ghost ≈ 0.6 computed on a synthetic sequence before any GPU run, redesign rule). Metric: support ghost = Σ outside·D / ΣD² `tools/temporal_light_metrics.py:146-154`, ROI = fixed rectangle `:69-77` |
| OIT M8 — 22's absence check vacuous on forward benches, control refused | RESOLVED | 22:134-137, :165-170 (absence set on the visibility path: D2, five `f16_exact.sh` cases, F13/F14 subset, F15 scenarios, `oit-backdrop`), 22:203-210 (`--dump-graph`, `pass_present`, request counts; control `always-present` with `--render-path visibility` on `base-grid-sun`, accepted by 03:66). New problem on set (e): m1 |
| Glass B1 — PAR-5 furnace fails by construction (emission removed, sheet outside grid) | RESOLVED | decision 12:157 (open furnace, fixture clarification, threshold unchanged); 35a:64-89 (env 0.5 as escape radiance, albedo-1 walls without emission, anchor (0.3, 2.1, 0.3) ⇒ origin (−2.1, 0.9, −2.1), probes y ∈ {0.9…2.7}; particles y ∈ [1.35, 2.25], x ∈ [−0.9, 0.9]: inside), 35a:149-153 (pre-check). Code: origin = anchor − (counts/2)·spacing `src/platform/metal/gi_passes.cpp:77`; escape returns `skyRadiance` `shaders/ddgi.metal:36`; Le removal moot without emission `:59`; out-of-grid 0 `shaders/gi_common.h:57` (no lookup outside) |
| Glass M1 — raster-glass half of the orbit clip unowned | RESOLVED (ownership); the new 26b fixture is inconsistent: new M1 | 26b:13-27 (group `glass`, `clip-glass-orbit`, lag control), 26b:69-75; 04:64, :202; 20b:2 Blocks 26b, 20b:157; 46:59 |
| Glass M2 — particle clip and `reseed` unowned | RESOLVED (ROI form: new m3) | 35b:1-18, :51-66 (`reseed` = `PARTICLE_CORRUPT_RESEED` 5, 02:181-182; 03:70), :85-99, :148-153 (expected flicker ≫ 0.02); 46:59 |
| Glass M3 — raster fog column unrunnable / unreferenced | RESOLVED (declared report-only) | 26b:24-26, :41-42, :63-66, :77-81; 25b:30-37 (`@fog` = R11 args + 17's media flags without `--lighting-denoise off`, refused by `src/core/launch_options.cpp:1391`); 27:79-82; 28:104-105; 03:145 (`raster_transport_under_fog_measured_not_validated`) |
| Decals B1 — DEC-7 at 1e-5 impossible on the RGBA16F unlit target | RESOLVED | decision 12:184 (float32-HDR arms only: mode R and the overflow pair in mode R; configuration narrowed, threshold unchanged); 40:7 (blocked by 44c), 40:97-100, :126-142 (E1 R, E4 R overflow), 40:164-168. Code: `resolveFormat(0, lighting)` RGBA32F with lighting `src/platform/metal/visibility_renderer.cpp:31-37` |
| Decals M1 — DEC-7/8/9 and PR-1 without owners by id; counts 35 | RESOLVED | 04:165-201, :239-243; 40:126-142, :267-269; 41:177-187, :304-306; 12:103-109; 46:57, :95-96 |
| Decals M2 — DEC-6 has no `f16_check` key; `dec-overflow` undefined | RESOLVED | 04:49-53 (key kind `script`), 04:198 (three DEC-6 keys, `/rig=`, control `--control no-overflow`), 04:249-251 (unit test + control); 38c:5-7, :104-142 (backend signature, summary JSON, no own lock), :197-198, :243-244; 41:173-176; 46:55 |
| Decals M3 — dead all-lobes `DECALS` twins; exact-17 count fails | RESOLVED | 38b2:21-25 (`feature_pipelines.h` unchanged: spec final ⇒ `serve` returns at `:43`, all-lobes never asked `:44-47`), 38b2:58-71 (harvested set, no all-lobes), 38b2:120-126 (count reported, not fixed; `jq` checks). Harvest-only `requestBoth` keeps `shadeMask` (`src/platform/metal/visibility_renderer.cpp:241-247`), filtered by `--constant 29` |

All 16 round-3 blockers and majors are resolved in the scoped tickets.

## New problems

### Blockers
None.

### Major

**M1 (26b) — `clip-glass-orbit` is defined twice, inconsistently, and its ROI as written cannot be evaluated.**
- Evidence: the Fixtures paragraph (26b:30-40) keeps the round-2 design: untextured pane G "base (0.9, 0.55, 0.25)", camera "circle of
  radius 4.5 m … about (0, 1.2, 0), azimuth 12°·sin(2πt / 4 s)", ROI "the projection of pane G per frame minus a 2-pixel band"; the Gate
  (26b:71-74) expects "about 3 px at the peak angular rate … against 24 px cells". The planner's late addition (26b:143-145) replaces the
  camera with 20b's (orbit about the back wall, radius 7.5 m, 2 s period) and says "the raster pane carries the checker texture" (which
  texture, on which channel, is not stated), with 4.6 px. Two frozen-before-run fixtures with different camera, texture and expected
  value. Independently, a per-frame projection is not an ROI the metric accepts: one fixed `xywh` / normalized rectangle per ROI for the
  whole clip (`tools/temporal_light_metrics.py:69-77`; 04's late addition 04:366-367 and 20b:14-16 say the same). No synthetic
  expectation of the control is computed (20b:95-102 has one), so the "redesign if the control passes" rule is only reachable after GPU
  runs.
- Why it matters: the implementer must pick a fixture; one reading gives an unevaluable ROI, the other leaves the texture undefined. The
  control's failing value cannot be stated before measurement as decision 12 requires.
- Fix: rewrite 26b's Fixtures and Gate from the late addition: 20b's scripted camera verbatim; pane G's base colour multiplied by 20b's
  pane-A checker texture (literal: 256×192, 16×12 cells, 0.25 / 1.0; it modulates `T_rgb` through `tint`, 25:75); ROI = the
  intersection rectangle over the 240 frames shrunk by 2 px, computed by the plan step (20b's rule); add the synthetic lag case for the
  `glass` group in `tools/test_f16_clip_check.py` (pane-A sequence with `T_rgb` tint, delay 1) and state its value; delete the
  "4.5 m / 4 s / 3 px / 24 px" text.

**M2 (45 row 6) — the "Opaque depth copy" budget is measured on a rig that has no depth-copy consumer.**
- Evidence: 45:55 defines `cost-glass-pane` as thin-walled with "its volume flag … off but the raster transport's foreground test (27b)
  is a consumer of the opaque depth copy". 27b sets the consumer bit `RasterVolume` only "while at least one live instance on the raster
  transport references a material with the volume feature" (27b:21-24); its raster branch is for "volume fragments only; thin-walled
  fragments never enter" (27b:35) and it asserts `opaque_depth_bytes == 0` on thin-walled rigs (27b:99). 23b creates the copy only when a
  consumer bit is set (23b:13). So in row 6's B arm the pass "Opaque depth copy" is absent, `--pass "Opaque depth copy"` (45:77) has
  nothing to read and `transparency.opaque_depth_bytes` is 0: the decision-13 row cannot be measured. (The B arm predates round 3; the
  row was re-edited in round 3, review m6, without noticing.)
- Fix: give row 6 a B arm with a consumer — e.g. `cost-glass-pane/volume=1` (thickness > 0, volume feature on, so 27b sets `RasterVolume`)
  or a separate `cost-glass-volume` rig, with `cost-glass-pane/bg=1` kept as A; correct 45:55; rows 5 and 7 stay on the thin pane.

### Minor

| id | ticket | problem | evidence | fix |
|---|---|---|---|---|
| m1 | 22 (and 04's `absence` key) | Absence set (e) `oit-backdrop` is launched "on both binaries" and its `pipelines.requests` compared with the base binary's, but the base binary (main 06750122) has neither the scenario nor `--transparency` (no `TransparencyValidation`, no option in `src/`), so its run is refused. | 22:165-170, :203-206; 04:362-365; `rg '"--transparency"\|oit-backdrop\|TransparencyValidation' src` → no hit | For (e) compare against the new binary's `--transparency off` run (pass list, requests, image), or drop (e) from the base comparison and keep its structural checks. |
| m2 | 22 | Stale text: "10 allocates its counters with the module … this ticket's allocation check fails by construction" and Proposed addition 1; 10 already allocates them at the first `requestAll`. | 22:76-80, :278-282; 10:21-25, :146-147 | Delete the Proposed addition and the "fails until 10 changes" sentence. |
| m3 | 35b | The clip ROIs are "the projections of the 30 particle discs … split into lit sheet and additive": not rectangles; the metric takes one fixed rectangle per ROI. | 35b:98-99; `tools/temporal_light_metrics.py:69-77` | Declare fixed rectangles (inner rectangle of the lit sheet's disc cluster, one per additive disc or the additive cluster) frozen by the plan step; restate the `reseed` expectation on them. |
| m4 | 40 / 38c | E4 (`dec-emission-overflow`) is said to use 38c's backend, whose signature takes one rig and compares its meshlet and overflow runs; E4 needs the overflow captures of two rigs (`decal-emission-restir` vs `-away`). 38c only notes "E4 of 40 uses its own E1 form". | 40:64-66, :141-142; 38c:104-111, :133 | Add a pair form to the backend (e.g. `/twin=RIG`, both runs forced overflow, E1 comparator) in 40's row of `tools/f16_decal_overflow.py`, or run E4 as an ordinary capture key pair with `--variant overflow`. |
| m5 | 15b | Feasibility bounds only the nearest-texel error of the opaque reference pane. The reference uses PCSS: blocker search radius `receiverDistance·tan(sunAngularRadius)` (`shaders/shadows.metal:404-407`) and filter taps at the resulting penumbra radius with the plain bias when no transmittance map is active (`:423-424`); on a pane with tan θ = 0.62 upslope taps a few millimetres away approach the 1.7 + 0.9 mm margin, so the OPAQUE reference may self-shadow slightly (LIT-2 max <= 3 %). | 15b:88-95; `shaders/shadows.metal:392-430` | Before LIT-2 is read, check that the `shadow` signal (3) of `lit-shadow-opaque@csm` is exactly 1 on the pane outside the umbrae and their band; report the minimum. |
| m6 | 00-index (outside the scoped list) | The index was last changed in round 2 (`git log`: da9287e3): no 26b row; rows 15b (no 18b), 18a (no 13a), 20a (no 13a / 13b), 15a (still 13b) and the appendix copies are stale. Scheduling from it would run 15b before 18b, where LIT-2 @csm fails by construction. | `00-index.md:38-46`, appendix `:162-168`; tickets 15b:2, 18a:2, 20a:2, 15a:2, 26b:1-9 | Regenerate the table, appendix, critical path and lanes from the tickets' Blocked-by lines before scheduling. |
| m7 | 26b (25b's `@fog` suffix) | `--volume-oracle <dir>/oracle.json`: the option takes an output directory, so the run writes a directory named `oracle.json`. | 26b:42; 25b:30-31; `src/core/launch_options.cpp:721` | Use `--volume-oracle <dir>/oracle`. |

Checked and found consistent (no item): 13b's every-frame ICB against `scene_draw_build` (`shaders/gpu_scene.metal:178-197`: only the
gate word decides reset, prefix and visible list are per-frame Instance-cull outputs); 12's PR-1 arithmetic and control; 35a's grid,
particle and wall coordinates against `gi_passes.cpp:77` and `gi_common.h:57`; 15b's launcher rules (`:1391`, shadow-map size bound);
20b's camera / ROI numbers; DEC-7 float32 argument in mode R; 38b2's harvest filtering; every name used by the scoped tickets that 02 / 03
should define (`TF_INDEXED_ADMITTED`, `MB_T_ADMITTED`, `TRANSPARENCY_PARAM_INDEXED`, `TRANSPARENCY_PARAM_SUN_CSM`, `TF_TEX_CASCADE0..3`,
`TF_TEX_PYRAMID`, `TF_TEX_OPAQUE_DEPTH`, `TF_COMPOSITE_ACC`, `TRANSPARENCY_REACTIVE_LIMIT`, `RT_CORRUPT_BLEND_OPAQUE`,
`RT_TRANSMITTANCE_BLEND_OPAQUE`, `SHADOW_CORRUPT_BLEND_DEPTH`, `TRANSPARENCY_CORRUPT_*` 0–14 incl. `_BLEND_GATE_OFF`,
`PARTICLE_CORRUPT_RESEED`, `PARTICLE_SORT_SLICES`, `GPUParticleLit`, `--debug-transparency-indexed`, `--particle-capacity`,
`transparent_draws_indexed_every_frame`, `raster_transport_under_fog_measured_not_validated`) exists in 02 / 03.

## Counts
Round-3 blockers and majors: 16 checked, 16 RESOLVED, 0 NOT RESOLVED.
New problems: Blockers 0, Major 2 (M1 26b fixture / ROI, M2 45 row 6 depth-copy rig), Minor 7.
