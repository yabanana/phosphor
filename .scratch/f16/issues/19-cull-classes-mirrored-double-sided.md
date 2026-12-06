# 19: One transparent draw stream: culling off, back faces discarded, mirrored instances, double-sided; the OVF-1 reruns of 14a–17
Roadmap: F16.1   Blocked by: 09b — the single transparent draw (culling at Metal's default, none) and the back-face discard of the unlit fragment (A2); 14a — the same discard in the lit fragment and the rig `lit-grid-half` (lit OVF-1, R5); 14b — the `_vc` stages and the rig `vc-unlit-blend` with its `/bg=1` twin (unlit OVF-1, R5); 15a, 15b, 16, 17 — the rigs `lit-shadow/alpha=0.5@rt`, `@csm`, `gi-room/alpha=0.5`, `fog-pane` and the fragments whose lit OVF-1 gates this ticket runs (R5), and 15a's indexed linked pipeline `{transparency_vs, transparency_lit_rt_fs}`, whose forced-overflow validation moved here (R5, round-3 OIT review M5); 11 — back-to-front ordering (OIT-5 on `cull-mixed-overflow`); 13b — the indexed draw of overflow frames and the evaluation kind `ovf-pair` (every OVF-1 gate here; the runner switch `--variant overflow` itself is 04's, directive S5); 44c — the D07 fix the lit OVF-1 gates of the lighting-module rigs (15a, 15b, 16, 17) need; 05 — `tools/f16_reference.py`; 02 — `GPUTransparencyParams::corrupt` and the constant `TRANSPARENCY_CORRUPT_CULL_MIRRORED` (= 9, 02's round-2 encoding of 03's value); 03 — `--debug-transparency-corrupt cull-mirrored`, `sun`, `unsorted`, `overflow-opaque`; 04 — bench rigs and runner keys; 01a — GPU lock; 01b — baselines (`build/reference-f16-base`, `build/f16-baseline/exact`, forced-Apple9 baselines)   Blocks: 43, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: a64bc9b9, 19b 74282748, 19c 2f403c23; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): OIT-1 2/2 (4/4 controls fail), OIT-5 `cull-mixed-overflow` 1/1 (1/1), LIT-1 1/1 (2/2), OVF-1 4/4 (4/4) plus 19c's OVF-1 3/3 (3/3), 59/59 keys; 18.19b.c1 / c5-c8 and 22.19b.c10-c12 PASS and 19.1 / 19.2 GREEN under forced Apple9; the pre-19 marker identity runs 18.19.c3 and c4 (exit 6) with their -cmp steps (exit 2) FAIL because the pre-F3 marker cannot render lit transparency; PARTIAL: per-merge identity against pre-19 not demonstrated (declared pre-F3 marker gap). Planning status before writing: ready (round 3 corrected). About one agent-day of code and fixtures (the negative-control branch, the `cull-*` rigs) plus
about 35 min of GPU for the OVF-1 reruns of 14a–17 (runner keys only, no code; R5).
Status update 2026-12-02: engine side merged as written, NOT verified (19, a64bc9b9; marker f16-battery/pre-19); runner side 19b being written.

Orchestrator note (2026-12-02, correctness review of the 19 merge, `.scratch/f16/reviews/19-correctness-review-2026-12-01.md` finding 1;
binding): the OIT-1 control sentence "`cull-mirrored`: Q3 disappears and Q4 appears, `e` ≈ 100 % on both" holds on the INDEXED path only.
On the default meshlet path the object stage's cone test (`shaders/transparency_draw.metal:100-103`, `MESHLET_CULL_CONE` for any
`--meshlet-cull` other than off) culls Q4's meshlet before the fragment, so the control can only remove faces there: Q3 disappears, Q4 stays
absent. The gate control still bites through Q3 (and OIT-5 through M2, LIT-1 through L2); normal frames are identical. Brief 19b models
this in C3 and never judges the control on a Q4 ROI nor pairs meshlet and overflow captures taken with the control. Declared, not a defect
(owner report).

Objective: the one transparent draw stream of the spec (culling off, A2) shows the right faces and shades them on the right side for
the three F5 cull classes — a single-sided material shows its front faces only (back faces discarded in the fragment, the mirrored
rule of F5 deciding which face is the back face), a mirrored instance shows the same faces as its unmirrored twin with the same side
and tangent handedness, a double-sided material shows both faces in one stream with the back face lit through the flipped normal —
and blended instances of different classes are composited in one global back-to-front order. Verified by OIT-1 on `cull-classes`,
LIT-1 on `cull-lit`, OIT-5 on `cull-mixed-overflow` and OVF-1 on `cull-classes` forced into overflow. In addition (R5) this ticket,
which lands after 13b, 14a, 14b, 15a, 15b, 16, 17 and 44c, runs the OVF-1 gate of decision 12 on the rigs of those tickets.

Contracts touched:
- The facing rule (spec "The Transparency pass", A2): in every transparent fragment (09b's unlit fragment, 14a's `transparency_lit_fs`
  and its `_vc` / `_rt` twins) a material without `MATERIAL_FLAG_DOUBLE_SIDED` discards when `frontFacing == (in.mirrored != 0)`, i.e.
  when `front = frontFacing != mirrored` (`shaders/material_shading.h:938`) is false; `discard_fragment()` leaves the rows unchanged
  (F16-S2). `[[front_facing]]` with counter-clockwise winding and the `mirrored` output of `transparency_mesh` / `transparency_vs`
  (N7; `shaders/meshlet.metal:518` pattern); tangent handedness of mirrored instances is folded into `tangent.w` by the stage
  (`meshlet.metal:514-515`). Render state (R10, N24): the Transparency pass and 13b's `encodeIcb` set **only** the winding
  (counter-clockwise, `setFrontFacingWinding`) and restore Metal's default (clockwise) when the encoder ends; culling is never set:
  `CullModeNone` is Metal's default and the validation layer rejects redundant state (CLAUDE.md; the tracked-state pattern of
  `encodeForward`, `src/platform/metal/scene_renderer.cpp:661-675`, reset at `:721`). This ticket verifies the rule where 09b, 13b and
  14a implement it and fixes what the fixtures expose; its own code is the negative-control branch below and the fixtures.
- Class of an instance (`src/renderer/scene_store.cpp:563-576`, enum `src/renderer/scene_extract.h:15-20`, GPU twin `slotClass`
  `shaders/meshlet.metal:48-51`): unchanged; it no longer selects a transparent draw (one range, one draw: 08, 09b). A library edit that
  flips `doubleSided` rebuilds the store (`scene_store.cpp:1114-1118`).
- Negative-control switch `--debug-transparency-corrupt cull-mirrored` (03's value): the fragments test `frontFacing` without the
  mirrored flip (`front = frontFacing`) when `p.corrupt == TRANSPARENCY_CORRUPT_CULL_MIRRORED` (02's constant = 9, the encoding of 03's
  `cull-mirrored`; field `corrupt` at offset 132 of 02's `GPUTransparencyParams`).
- Indexed overflow: 13b executes the overflow ICB with the same fragments and the same single render state (winding only), so the
  discard applies there too.
- RT twin (18a): double-sided -> instance option 1 (`shaders/rt_scene.metal:69`); nothing to add here.
- OVF-1 reruns (R5): no code; the runner keys below use 04's `--variant overflow` (`--debug-meshlets 1 --debug-meshlets-corrupt
  count`, A11, directive S5) and 13b's evaluation kind `ovf-pair` on the rigs the earlier tickets defined. Self-check lines of the
  pair (round-3 OIT review m15): `fog-pane` carries `--debug-lighting 1`, which the launcher requires (`--fog-homogeneous` needs
  `--volume-oracle`, which needs `--debug-lighting N`, `src/core/launch_options.cpp:1341-1342`), and `gi-room`'s flag set enables the
  GI invariant checker only with it; the flag is kept, and the pair is valid only when every `LIGHTING check … PASS` / volume-oracle
  line of both captures reports PASS and the forced capture's only failing line is the meshlet self-check with the reason "overflow"
  (04's rule: exit 1 accepted only for that reason). A lighting or volume check failing in overflow frames is a finding against the
  overflow receivers (13a) or D07 (44c), reported, never a pass.
- No new pipeline descriptor, no archive change, no graph change, nothing in the graph key.

F16 path matrix:
- meshlet: gates below. indexed overflow: OVF-1 unlit form on `cull-classes` and `vc-unlit-blend/alpha=0.5`, lit form on the rigs of
  14a, 15a, 15b, 16, 17 (below).
- forced Apple9: `cull-classes` and `cull-lit` with `--force-family apple9 --pipeline-sync`, same gates on forced pairs (N2: no
  preset-dependent pass in these configurations).
- `--rt on/off`: gates at `--rt off`; `cull-lit` rerun with `--rt on --shadows rt` (15a merged: blocker; LIT-2 thresholds; the ray
  origin uses the derivative normal oriented by the sun, independent of winding).
- reconstruction: native = gates; MetalFX temporal: N/A — no reconstruction input depends on facing (20a covers the mode on unlit
  panes); MetalFX denoised: excluded (B3, A6).
- fog / atmosphere / clouds: N/A for facing — fog depends on pixel and depth only (17); `fog-pane`'s OVF-1 rerun covers the fogged
  rows on the indexed path.
- mirrored instances: this ticket.
- runtime activation: a material edit that flips `doubleSided` on a blended material: `cull-classes/toggle=1` (Q5's material
  alternates double-sided / single-sided every 30 frames through mutable ECS access, the pattern of
  `src/testbench/material_validation.cpp:1182-1199`) must show Q5 appear and disappear without a validation message (22 judges hitches;
  the rig is internal to the bench's `update()` and needs no `--material-toggle-every`).
- partial render: N/A — no imageblock change. async-compute and graph-transients: `cull-classes` with each flag == plain, 0 ULP.
- scenes without the feature (directive S9: on the visibility path): nothing changes (no code outside the pass): `tools/f16_exact.sh`
  (five visibility-path cases, Sponza D2 among them) PFM `cmp`-identical to `build/f16-baseline/exact`. `visual_check` ×4 is the
  forward regression only.

Fixtures (bench of 04; 1280×720, 128 frames, capture frame 127, fixed timestep, seed 1, static, `--upscaler native`, environment 0):
- `cull-classes` (unlit; every material KHR_materials_unlit, so that the `/bg=1` twin and the rig run the same opaque resolve module;
  flags of 09b's OIT rigs with `--lighting-denoise off`): opaque floor y = 0, 16×16 m, colour 0.5, and opaque back wall z = −3,
  16×6 m, colour 0.4; six quads 1×1 m at y = 1.2, z = 0, BLEND, alpha 0.5, no texture: Q1 x = −3.75 single-sided, normal +z (towards
  the camera); Q2 x = −2.25 single-sided, normal −z; Q3 x = −0.75 single-sided, normal +z, instance scale (−1, 1, 1); Q4 x = 0.75
  single-sided, normal −z, scale (−1, 1, 1); Q5 x = 2.25 double-sided, normal −z; Q6 x = 3.75 double-sided, normal +z. Colours
  (0.9, 0.2, 0.1), (0.1, 0.9, 0.2), (0.1, 0.3, 0.9), (0.9, 0.8, 0.1), (0.8, 0.1, 0.8), (0.1, 0.8, 0.8). Plus a closed unit cube
  (`generateCube`, face order +X, −X, +Y, −Y, +Z, −Z: `src/scene/procedural.cpp:169-200`), double-sided, colour (0.6, 0.6, 0.6), alpha
  0.5, centred (0, 2.8, 0), rotated yaw 30° pitch 20° (two fragments per pixel, front and back faces, in one instance). Plus the
  multi-instance pair for the submission-order control (directive S13, round-3 OIT review m6): Q7 1×1 m centred (−2.5, 4.2, 0.5)
  and Q8 1×1 m centred (−2.2, 4.2, −0.5), both single-sided facing +z, BLEND alpha 0.5, unlit, colours (0.9, 0.9, 0.1) and
  (0.1, 0.1, 0.9), sharing the quad mesh of Q1–Q6, created consecutively Q7 then Q8 (front first, so slot order is the reverse of the
  depth order; a doctest of the rig asserts `slot(Q7) < slot(Q8)` from the store and that the pair overlaps no other primitive);
  their screen overlap is about 32 × 59 px at 1280×720 (x ∈ [−0.36, −0.31], y ∈ [0.29, 0.39] in tangent units at depths 6.5 m and
  7.5 m). Camera (0, 1.8, 7) -> (0, 1.8, 0), fovY 60°. Expected visible quads: Q1, Q3, Q5, Q6, Q7, Q8; at most 2 fragments per pixel.
  `/bg=1` without the blended primitives.
- `cull-lit-opaque` / `cull-lit-alpha1` (14a's LIT-1 configuration, featureless and **untextured**, decision 12): opaque floor and
  wall as above with base 0.5 / 0.4, roughness 1; three quads 1.5×1.5 m at y = 1.2, z = 0, base 0.8, roughness 0.5, metallic 0, no
  texture: L1 x = −2 single-sided facing +z; L2 x = 0 the same with scale (−1, 1, 1); L3 x = 2 double-sided facing −z (seen from the
  back). Sun irradiance 3.0, towards the sun normalize(0.4, 0.5, 0.77); point light (2, 1.2, −1.5) (behind L3), intensity 15, range 8.
  Camera (0, 1.2, 5) -> (0, 1.2, 0), fovY 60°. `-alpha1`: BLEND alpha 1; `-opaque`: OPAQUE.
- `cull-lit-alpha1/normal-tex=1` / `cull-lit-opaque/normal-tex=1` (reported, not gated: decision 12 gates LIT only on untextured
  materials): the same quads with a constant tangent-space normal texture (0.3, 0.2, 0.93), so that a wrong tangent handedness on the
  mirrored L2 changes its lit result (the facing of the gated rig does not see handedness).
- `cull-mixed-overflow` (unlit, flags of `cull-classes`): six quads 2×2 m with coincident x, y centres (0, 1.2), at z = 0, −0.1, …,
  −0.5, all facing the camera, alpha 0.5, colours as above in that order: z = 0 single-sided; −0.1 double-sided; −0.2 single-sided
  with scale (−1, 1, 1); −0.3 double-sided; −0.4 single-sided; −0.5 double-sided (three classes interleaved in depth: a class-major
  submission is not back to front); created front to back (the sort must reverse them); 6 fragments per pixel on the overlap (2 above
  K = 4).
- OVF-1 rerun rigs (defined by their tickets, used here unchanged): `lit-grid-half` and `/bg=1` (14a; `--lighting legacy`, no lighting
  module); `vc-unlit-blend/alpha=0.5` and `vc-unlit-blend/bg=1` (14b); `lit-shadow/alpha=0.5@rt`, `lit-shadow/alpha=0.5@csm` and their
  `/bg=1` twins (15a / 15b); `gi-room/alpha=0.5` and `/bg=1` (16); `fog-pane` and `fog-pane-bg` (17); with each ticket's flags.

Reference: `cull-classes` and `cull-mixed-overflow`: `tools/f16_reference.py` (ticket 05) with the analytic quads and cube faces in world
space; a face of a single-sided material is kept when its **authored** outward normal (mesh normal through the inverse-transpose of the
instance matrix) faces the camera, both faces otherwise; composited back to front over the `/bg=1` capture. For overflow pixels the
reference is the exact back-to-front composite of every fragment (05's tool never models the row merge; decision 12 measures OIT-5
against the exact composite, "a sorted stream is exact with one row"). `cull-lit`: the engine's own opaque path (`-opaque`), which
handles the three classes since F5 (`tests/test_procedural.cpp`, the mirrored batches). OVF-1: the meshlet capture of the same rig and
binary. Noise: none. Bands: depth-tie band 1e-5 relative (OIT), 1-pixel silhouette (LIT-1).

Gates (decision 12, frozen, copied verbatim):
- [x] OIT-1 rows not exceeded — `e` over pixels with 1..K fragments, depth-tie band excluded: p99 <= 0.3 %, max <= 0.5 %, on
      `cull-classes` — negative controls: reference composited in submission order (decision 12; 05's `submission-order` = instance
      slot order), evaluated on the overlap of the multi-instance pair Q7 / Q8, where slot order is the reverse of depth order
      (directive S13, round-3 review m6: two faces of the one cube instance have no slot order): Q8 composited over Q7 gives red
      0.5·0.1 + 0.25·0.9 = 0.275 instead of 0.5·0.9 + 0.25·0.1 = 0.475 (background term equal), `e` of tens of percent; and
      `cull-mirrored`: Q3 disappears and Q4 appears, `e` ≈ 100 % on both; each must exceed max 0.5 %. The cube keeps its role for the
      facing of a double-sided closed mesh (both faces present, OIT-1 on its pixels).
- [x] OIT-5 overflow error — `e` over overflow pixels, coherent submission (sorted): p99 <= 0.5 %, on `cull-mixed-overflow` — decision
      12's control: unsorted submission of the same fixture (`--debug-transparency-corrupt unsorted`, ticket 11's switch) reported next
      to it (declared, not gated); failing control: `cull-mirrored` (the mirrored single-sided quad at z = −0.2 is discarded: 5 instead
      of 6 fragments), must exceed p99 0.5 %.
- [x] LIT-1 alpha 1 = opaque, shadows off — `e` over the surface mask minus a 1-pixel silhouette band: p99 <= 1 %, max <= 3 %, on
      `cull-lit` (untextured) — negative controls: sun term dropped from the blended path (`--debug-transparency-corrupt sun`), and
      `cull-mirrored` (L2 discarded), each must exceed max 3 %.
- [x] OVF-1 forced overflow = meshlet, unlit rigs: 0 ULP, on `cull-classes` (this ticket) and `vc-unlit-blend/alpha=0.5` (14b's rig,
      R5) — precondition (13b's rule, round-2 OIT review m9): the background twin (`cull-classes/bg=1`, `vc-unlit-blend/bg=1`) meshlet
      == forced overflow, 0 ULP, recorded before the gate is evaluated (a failing precondition stops the evaluation and goes to the
      planner; the threshold does not move) — negative control: blended instances left in the opaque overflow passes
      (`--debug-transparency-corrupt overflow-opaque`, 13a): the alpha-0.5 surfaces become opaque, must differ.
- [x] OVF-1 forced overflow = meshlet, lit rigs: mean abs <= 2e-3 (the F15 overflow rule, over the frame and over each blended-object
      ROI, `tools/f15_transport_overflow_check.sh:7`), on `lit-grid-half` (14a), `lit-shadow/alpha=0.5@rt` (15a),
      `lit-shadow/alpha=0.5@csm` (15b), `gi-room/alpha=0.5` (16, same seed and frame count) and `fog-pane` (17) — negative control:
      `--debug-transparency-corrupt overflow-opaque` (13a): the half-transparent surfaces become opaque under their rows, mean abs over
      the ROIs ≫ 2e-3. The rigs with a lighting module (15a, 15b, 16, 17) are evaluated with 44c's D07 fix in the tree (blocker);
      `lit-grid-half` has no lighting module (D07 not involved).
Ticket acceptance:
- [ ] `cull-lit/normal-tex=1`: LIT-1's statistics (p99, max, mean of `e`) and the L1-vs-L2 perturbed-normal symmetry measured and
      published in `docs/opt-log.md` (reported, not gated: decision 12 restricts LIT gates to untextured materials; a constant texel
      makes the derivatives irrelevant, recorded as the reason the number is expected small). — open at the final battery (attempt 6): `cull-lit/normal-tex=1` LIT-1 statistics are measured on the final binary (18.1 `cull-lit-stats`, reported, not gated) but not published in `docs/opt-log.md` (no entry)
- [x] `cull-classes/toggle=1`: Q5 present in the frames where its material is double-sided and absent otherwise (each capture 0 px
      against `cull-classes` or against its single-sided twin); 0 validation messages.
- [x] API + shader validation on `cull-classes` (`--frames 8 --no-pipeline-archive`) and on `cull-classes` with `--variant overflow`:
      0 messages (the layer rejects redundant state, R10); `fallbackDraws == 0`.
- [x] Moved from 15a (R5, round-3 OIT review M5): `lit-shadow-alpha1@rt` with `--variant overflow --no-pipeline-archive` under API +
      shader validation: 15a's indexed linked pipeline `{transparency_vs, transparency_lit_rt_fs}` draws (exit code 1 only with the
      self-check reason "overflow"), 0 validation messages, `fallbackDraws == 0`, RT counters `opaqueAlphaTests` contribution 0. — final battery (attempt 6): 22.19b.c11.api PASS (RT run: API layer only) and 22.19b.c12 `rt.opaque_alpha_tests == 0` PASS

Feasibility: face selection is a function of `[[front_facing]]`, the winding the pass sets and the instance flag, already validated on
the opaque path through the same expression (`material_shading.h:938`); unlit quads are constant colour: OIT-1's bound was met by the
spike on full-screen planes (0.0012–0.0022 absolute, decision 02). `cull-mixed-overflow`: the quads do not interpenetrate, so the
instance order of 11 is the per-pixel depth order and the merge of the two farthest rows is exact up to half-float rounding (decision
12: "a sorted stream is exact with one row"; F16-S2 measured 0.004–0.006 absolute on order-1 values, a thin margin that is reported);
a class-major submission would not be sorted and would fail it. `cull-lit` differs from 14a's fixture only by facing and mirroring.
OVF-1 unlit: same fragment function, same rows, same order for tied sort keys in both paths (decision 12), provided the background
precondition holds; lit: the F15 overflow bound covers the opaque background's module difference (`visibility_resolve` vs the plain
or lit overflow fragment), and 44c removes the D07 difference of the lighting-module rigs.
Identity: scenes without blended materials 0 px (`visual_check`, F13/F14 corpus, `f15_check`); 09b's and 14a's fixtures 0 ULP against
their captures before this ticket. Module: the same on both sides of each comparison (unlit rigs: exact opaque resolve in rig and
`/bg=1` twin; `cull-lit`: fast, featureless).
Determinism: bit-reproducible; within K the image is independent of the submission order (OIT-2, 09b).
Cost: no shader work beyond one branch per transparent fragment (already in 09b / 14a); back faces of single-sided materials are
rasterised and discarded (declared cost of the single stream: at most the covered area of the back faces). Budget: inside
"Transparency pass present" (<= 0.40 ms, decision 13). No memory, no struct growth. D2 band: not applicable (no code Sponza runs
changes; pass absent).
Commands (runner takes the lock; every capture `--pipeline-sync`; every command line checked against `src/core/launch_options.cpp`,
R19: the unlit and `cull-lit` rigs use no F10+ flag and environment 0, `:1391`; the lit OVF-1 rigs reuse their tickets' accepted
flag sets; `--variant overflow` appends `--debug-meshlets 1 --debug-meshlets-corrupt count`, accepted with `--geometry-path mesh`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU)
- `python3 -I tools/f16_check.py --run --expect green --only cull-classes --only cull-lit --only cull-mixed-overflow --out
  build/f16-check/t19` (rigs, `/bg=1` twins, 4 controls, 1 reported: about 12 captures, 4 min GPU); `--report-only --only
  cull-lit/normal-tex=1` (2 captures); `--family apple9 --only cull-classes --only cull-lit`; `--validate --only cull-classes`
- OVF-1: `python3 -I tools/f16_check.py --run --expect green --variant overflow --only cull-classes --only vc-unlit-blend --only
  lit-grid-half --only lit-shadow/alpha=0.5@rt --only lit-shadow/alpha=0.5@csm --only gi-room/alpha=0.5 --only fog-pane --out
  build/f16-check/t19-ovf` (7 rigs × (meshlet, forced, control) + 2 background preconditions: about 23 captures, about 30 min GPU
  with the 256-frame `gi-room`; battery pause between the unlit and lit blocks); `--variant overflow --validate --only
  lit-shadow-alpha1@rt` with `--extra=--no-pipeline-archive` (the check moved from 15a, 1 capture, 1 min)
- one capture: `build/release/phosphor --scene procedural --bench 2 --material-scenario cull-classes --render-path visibility
  --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post
  --upscaler native --transparency on --resolution 1280x720 --frames 128 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing
  --pipeline-sync --capture-linear build/f16-check/t19/cull-classes/engine.pfm --capture-linear-frame 127 --capture-linear-signal hdr
  --report build/f16-check/t19/cull-classes/report.json`
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and `EXTRA_ARGS=` each graph
  debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min);
  `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t19` and `cmp` against `build/f16-baseline/exact`
  (≈2 min).
Timebox and fallback: N/A for facing (fixed-function facing and one fragment branch). An OIT-5 failure on `cull-mixed-overflow` is
first tested against 13b's mesh-order gate (R9, round-2 review M6: `oit-quads/order=sorted` meshlet == forced overflow, 0 ULP): a
mesh-order failure takes R9's fixed fallback (transparent draws through the indexed path every frame), not A5. An OVF-1 rerun that fails is reported against
the ticket that owns the rig's fragment (13b for the indexed path, 14a–17 for the term), never closed by a threshold change.
Out of this ticket: back-to-front ordering itself (11); the indexed draw (13b); the LIT, SHD and FOG gates of the rerun rigs (14a–17);
rays against double-sided blended instances (18a); raster-transport faces of closed glass (26, 27); particles (camera-facing, 33b).

Round 1 changes: B1/A2 (one stream with culling off, back faces discarded in the fragment; the per-class draws, the class-major
measurement and the former proposed additions are removed; `cull-mixed-overflow` becomes an OIT-5 gate that a class-major submission
would fail), M4 (OIT-1's decision-12 control evaluated on the cube, where it can fail; `cull-mirrored` = facing test without the
mirrored flip), M3 (OVF-1 unlit form), OIT-2 removed from this ticket (the rig's instances have distinct sort keys, so no order can be
permuted; OIT-2 stays with 09b's tied planes), m5 (blocked by 09b, not 09), unlit opaque materials in `cull-classes` (same resolve
module as its `/bg=1` twin), M2/A6, N2, A11, N17 (01a/01b, 04).

## Round 2 changes

- m4: the reference sentence no longer says it "applies the merge rule": 05's tool never models the merge; OIT-5 is measured against
  the exact back-to-front composite of every fragment (decision 12).
- m13: LIT-1 is gated on the untextured `cull-lit` (decision 12's "featureless untextured materials"); the normal-textured form
  (`/normal-tex=1`, mirrored tangent handedness) is measured and reported, not gated.
- R5 (round-2 OIT review m3 and the decals-closure list of gate-only edges): this ticket, which lands after 13b, now runs the OVF-1
  gates of 14a (`lit-grid-half`), 14b (`vc-unlit-blend/alpha=0.5`), 15a, 15b, 16 and 17 on their rigs; the edges 14a ← 13b,
  14b ← 13b and 15a / 15b / 16 / 17 ← 44c are removed there and 19 gains 14b, 15a, 15b, 16, 17 and 44c as blockers (19 blocks only 43,
  which already waits for all of them: the critical path does not grow).
- Round-2 OIT review m9 applied to the unlit OVF-1 gates: background precondition (`/bg=1` meshlet == forced overflow, 0 ULP).
- R10 / m1: the render state sets only the winding and restores it; `CullModeNone` (Metal's default) is never set.
- m11: stale "13" references renamed (13a, 13b); "33" renamed 33b.
- R1: the control reads `p.corrupt == TRANSPARENCY_CORRUPT_CULL_MIRRORED` (02's round-2 constant, 9).
- R19: command lines checked against the launcher.
- R9 / review M6: an OIT-5 failure here is first checked against 13b's mesh-order gate and routed to R9's indexed-path fallback.

## Round 3 changes

- OIT review m6 / directive S13: OIT-1's submission-order control is evaluated on a multi-instance pair (Q7 created before Q8, Q7 in
  front, overlap about 32 × 59 px) where 05's slot order is defined and wrong; the cube no longer carries it (its faces belong to one
  instance), and keeps its facing role.
- OIT review m15: the `fog-pane` OVF-1 pair keeps `--debug-lighting 1` (launcher rule `src/core/launch_options.cpp:1341-1342`); every
  lighting / volume self-check line must be PASS in both captures, the only accepted failure is the meshlet overflow line (04's rule).
- OIT review M5 (consequence in 15a): the forced-overflow validation of 15a's indexed linked pipeline moves here (R5: this ticket lands
  after 13b and 15a); 15a's Blocked-by reason updated.
- Directive S5: `--variant overflow` is 04's switch; 13b provides the indexed draw and `ovf-pair`.
- OIT review m14: `visual_check` runs four times. Directive S9: "scenes without the feature" on the visibility path.
- Directive S13: Blocks line = 43, 45, 46 (reverse of the Blocked-by lines).
