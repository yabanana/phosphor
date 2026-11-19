# 19: One transparent draw stream: culling off, back faces discarded, mirrored instances, double-sided
Roadmap: F16.1   Blocked by: 09b — the single transparent draw with `CullModeNone` and the back-face discard of the unlit fragment (A2); 14a — the same discard in the lit fragment and the `corrupt` field of the parameter block (`cull-lit`); 11 — back-to-front ordering (OIT-5 on `cull-mixed-overflow`); 13b — the indexed draw of overflow frames (OVF-1 on `cull-classes`); 05 — `tools/f16_reference.py`; 03 — `--debug-transparency-corrupt cull-mirrored`, `unsorted`, `overflow-opaque`; 04 — bench rigs and runner keys; 01 — GPU lock, baselines   Blocks: 43
Status: ready (round 1 corrected); about one agent-day. The unlit fixtures can start when 09b, 11 and 13 land, `cull-lit` when 14a
lands.

Objective: the one transparent draw stream of the spec (culling off, A2) shows the right faces and shades them on the right side for
the three F5 cull classes — a single-sided material shows its front faces only (back faces discarded in the fragment, the mirrored
rule of F5 deciding which face is the back face), a mirrored instance shows the same faces as its unmirrored twin with the same side
and tangent handedness, a double-sided material shows both faces in one stream with the back face lit through the flipped normal —
and blended instances of different classes are composited in one global back-to-front order. Verified by OIT-1 on `cull-classes`,
LIT-1 on `cull-lit`, OIT-5 on `cull-mixed-overflow` and OVF-1 on `cull-classes` forced into overflow.

Contracts touched:
- The facing rule (spec "The Transparency pass", A2): in every transparent fragment (09b's unlit fragment, 14a's `transparency_lit_fs`
  and its `_vc` / `_rt` twins) a material without `MATERIAL_FLAG_DOUBLE_SIDED` discards when `frontFacing == (in.mirrored != 0)`, i.e.
  when `front = frontFacing != mirrored` (`shaders/material_shading.h:938`) is false; `discard_fragment()` leaves the rows unchanged
  (F16-S2). `[[front_facing]]` with counter-clockwise winding (the pass sets it explicitly; Metal defaults to clockwise) and the
  `mirrored` output of `transparency_mesh` / `transparency_vs` (N7; `shaders/meshlet.metal:518` pattern); tangent handedness of
  mirrored instances is folded into `tangent.w` by the stage (`meshlet.metal:514-515`). This ticket verifies the rule where 09b and
  14a implement it and fixes what the fixtures expose; its own code is the negative-control branch below and the fixtures.
- Class of an instance (`src/renderer/scene_store.cpp:563-576`, enum `src/renderer/scene_extract.h:15-20`, GPU twin `slotClass`
  `shaders/meshlet.metal:48-51`): unchanged; it no longer selects a transparent draw (one range, one draw: 08, 09b). A library edit that
  flips `doubleSided` rebuilds the store (`scene_store.cpp:1114-1118`).
- Negative-control switch `--debug-transparency-corrupt cull-mirrored` (option owned by 03; value in `GPUTransparencyParams::corrupt`,
  field proposed by 14a): the fragments test `frontFacing` without the mirrored flip (`front = frontFacing`).
- Indexed overflow: 13 executes the overflow ICB with one state (`CullModeNone`, the B1 fix) and the same fragments, so the discard
  applies there too.
- RT twin (18a): double-sided -> instance option 1 (`shaders/rt_scene.metal:69`); nothing to add here.
- No new pipeline descriptor, no archive change, no graph change, nothing in the graph key.

F16 path matrix:
- meshlet: gates below. indexed overflow: OVF-1 unlit form on `cull-classes` forced into overflow (below).
- forced Apple9: `cull-classes` and `cull-lit` with `--force-family apple9 --pipeline-sync`, same gates on forced pairs (N2: no
  preset-dependent pass in these configurations).
- `--rt on/off`: gates at `--rt off`; `cull-lit` rerun with `--rt on --shadows rt` once 15a is merged (LIT-2 thresholds; the ray origin
  uses the derivative normal oriented by the sun, independent of winding).
- reconstruction: native = gates; MetalFX temporal: N/A — no reconstruction input depends on facing (20a covers the mode on unlit
  panes); MetalFX denoised: excluded (B3, A6).
- fog / atmosphere / clouds: N/A — fog depends on pixel and depth only (17).
- mirrored instances: this ticket.
- runtime activation: a material edit that flips `doubleSided` on a blended material: `cull-classes/toggle=1` (Q5's material
  alternates double-sided / single-sided every 30 frames through mutable ECS access, the pattern of
  `src/testbench/material_validation.cpp:1182-1199`) must show Q5 appear and disappear without a validation message (22 judges hitches).
- partial render: N/A — no imageblock change. async-compute and graph-transients: `cull-classes` with each flag == plain, 0 ULP.
- scenes without the feature: nothing changes (no code outside the pass): `visual_check` 0 px.

Fixtures (bench of 04; 1280×720, 128 frames, capture frame 127, fixed timestep, seed 1, static, `--upscaler native`, environment 0):
- `cull-classes` (unlit; every material KHR_materials_unlit, so that the `/bg=1` twin and the rig run the same opaque resolve module;
  flags of 09b's OIT rigs with `--lighting-denoise off`): opaque floor y = 0, 16×16 m, colour 0.5, and opaque back wall z = −3,
  16×6 m, colour 0.4; six quads 1×1 m at y = 1.2, z = 0, BLEND, alpha 0.5, no texture: Q1 x = −3.75 single-sided, normal +z (towards
  the camera); Q2 x = −2.25 single-sided, normal −z; Q3 x = −0.75 single-sided, normal +z, instance scale (−1, 1, 1); Q4 x = 0.75
  single-sided, normal −z, scale (−1, 1, 1); Q5 x = 2.25 double-sided, normal −z; Q6 x = 3.75 double-sided, normal +z. Colours
  (0.9, 0.2, 0.1), (0.1, 0.9, 0.2), (0.1, 0.3, 0.9), (0.9, 0.8, 0.1), (0.8, 0.1, 0.8), (0.1, 0.8, 0.8). Plus a closed unit cube
  (`generateCube`, face order +X, −X, +Y, −Y, +Z, −Z: `src/scene/procedural.cpp:169-200`), double-sided, colour (0.6, 0.6, 0.6), alpha
  0.5, centred (0, 2.8, 0), rotated yaw 30° pitch 20° (two fragments per pixel, front and back faces, in one instance). Camera
  (0, 1.8, 7) -> (0, 1.8, 0), fovY 60°. Expected visible quads: Q1, Q3, Q5, Q6; at most 2 fragments per pixel. `/bg=1` without the
  blended primitives.
- `cull-lit-opaque` / `cull-lit-alpha1` (14a's LIT-1 configuration, featureless; a constant normal texture is used, so the LIT gate
  stays independent of derivatives): opaque floor and wall as above with base 0.5 / 0.4, roughness 1; three quads 1.5×1.5 m at y = 1.2,
  z = 0, base 0.8, roughness 0.5, metallic 0, a constant tangent-space normal texture (0.3, 0.2, 0.93): L1 x = −2 single-sided facing +z;
  L2 x = 0 the same with scale (−1, 1, 1); L3 x = 2 double-sided facing −z (seen from the back). Sun irradiance 3.0, towards the sun
  normalize(0.4, 0.5, 0.77); point light (2, 1.2, −1.5) (behind L3), intensity 15, range 8. Camera (0, 1.2, 5) -> (0, 1.2, 0), fovY 60°.
  `-alpha1`: BLEND alpha 1; `-opaque`: OPAQUE.
- `cull-mixed-overflow` (unlit, flags of `cull-classes`): six quads 2×2 m with coincident x, y centres (0, 1.2), at z = 0, −0.1, …,
  −0.5, all facing the camera, alpha 0.5, colours as above in that order: z = 0 single-sided; −0.1 double-sided; −0.2 single-sided
  with scale (−1, 1, 1); −0.3 double-sided; −0.4 single-sided; −0.5 double-sided (three classes interleaved in depth: a class-major
  submission is not back to front); created front to back (the sort must reverse them); 6 fragments per pixel on the overlap (2 above
  K = 4).

Reference: `cull-classes` and `cull-mixed-overflow`: `tools/f16_reference.py` (ticket 05) with the analytic quads and cube faces in world
space; a face of a single-sided material is kept when its **authored** outward normal (mesh normal through the inverse-transpose of the
instance matrix) faces the camera, both faces otherwise; composited back to front over the `/bg=1` capture; for overflow pixels the
reference applies the merge rule of the spec (decision 12, OIT-5). `cull-lit`: the engine's own opaque path (`-opaque`), which handles
the three classes since F5 (`tests/test_procedural.cpp`, the mirrored batches). Noise: none. Bands: depth-tie band 1e-5 relative
(OIT), 1-pixel silhouette (LIT-1).

Gates (decision 12, frozen, copied verbatim):
- [ ] OIT-1 rows not exceeded — `e` over pixels with 1..K fragments, depth-tie band excluded: p99 <= 0.3 %, max <= 0.5 %, on
      `cull-classes` — negative controls: reference composited in submission order (decision 12), evaluated on the cube's pixels, where
      it can fail (M4): the cube's −Z face (a back face after the rotation) is submitted after its +Z face (front), so the submission
      composite puts the back face on top, `e` of tens of percent; and `cull-mirrored`: Q3 disappears and Q4 appears, `e` ≈ 100 % on
      both; each must exceed max 0.5 %.
- [ ] OIT-5 overflow error — `e` over overflow pixels, coherent submission (sorted): p99 <= 0.5 %, on `cull-mixed-overflow` — decision
      12's control: unsorted submission of the same fixture (`--debug-transparency-corrupt unsorted`, ticket 11's switch) reported next
      to it (declared, not gated); failing control: `cull-mirrored` (the mirrored single-sided quad at z = −0.2 is discarded: 5 instead
      of 6 fragments), must exceed p99 0.5 %.
- [ ] LIT-1 alpha 1 = opaque, shadows off — `e` over the surface mask minus a 1-pixel silhouette band: p99 <= 1 %, max <= 3 %, on
      `cull-lit` — negative controls: sun term dropped from the blended path (`--debug-transparency-corrupt sun`), and `cull-mirrored`
      (L2 discarded), each must exceed max 3 %.
- [ ] OVF-1 forced overflow = meshlet, unlit rigs: `cull-classes` forced (`--debug-meshlets 1 --debug-meshlets-corrupt count`, A11) vs
      meshlet capture: 0 ULP — negative control: blended instances left in the opaque overflow passes (`--debug-transparency-corrupt
      overflow-opaque`, 13): the alpha-0.5 quads become opaque, must differ.
Ticket acceptance:
- [ ] `cull-classes/toggle=1`: Q5 present in the frames where its material is double-sided and absent otherwise (each capture 0 px
      against `cull-classes` or against its single-sided twin); 0 validation messages.
- [ ] API + shader validation on `cull-classes` (`--frames 8 --no-pipeline-archive`): 0 messages (the layer rejects redundant state);
      `fallbackDraws == 0`.

Feasibility: face selection is a function of `[[front_facing]]`, the winding the pass sets and the instance flag, already validated on
the opaque path through the same expression (`material_shading.h:938`); unlit quads are constant colour: OIT-1's bound was met by the
spike on full-screen planes (0.0012–0.0022 absolute, decision 02). `cull-mixed-overflow`: the quads do not interpenetrate, so the
instance order of 11 is the per-pixel depth order and the merge of the two farthest rows is exact up to half-float rounding (decision
12: "a sorted stream is exact with one row"; F16-S2 measured 0.004–0.006 absolute on order-1 values, a thin margin that is reported);
a class-major submission would not be sorted and would fail it. `cull-lit` differs from 14a's fixture only by facing and mirroring; L2
carries a normal texture so that a wrong handedness on the mirrored instance changes the lit result.
Identity: scenes without blended materials 0 px (`visual_check`, F13/F14 corpus, `f15_check`); 09b's and 14a's fixtures 0 ULP against
their captures before this ticket. Module: the same on both sides of each comparison (unlit rigs: exact opaque resolve in rig and
`/bg=1` twin; `cull-lit`: fast, featureless).
Determinism: bit-reproducible; within K the image is independent of the submission order (OIT-2, 09b).
Cost: no shader work beyond one branch per transparent fragment (already in 09b / 14a); back faces of single-sided materials are
rasterised and discarded (declared cost of the single stream: at most the covered area of the back faces). Budget: inside
"Transparency pass present" (<= 0.40 ms, decision 13). No memory, no struct growth. D2 band: not applicable (no code Sponza runs
changes; pass absent).
Commands (runner takes the lock; every capture `--pipeline-sync`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU)
- `python3 -I tools/f16_check.py --run --expect green --only cull-classes --only cull-lit --only cull-mixed-overflow --out
  build/f16-check/t19` (rigs, `/bg=1` twins, 4 controls, 1 reported: about 12 captures, 4 min GPU); `--variant overflow --only
  cull-classes` (3 captures); `--family apple9 --only cull-classes --only cull-lit`; `--validate --only cull-classes`
- one capture: `build/release/phosphor --scene procedural --bench 2 --material-scenario cull-classes --render-path visibility
  --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post
  --upscaler native --transparency on --resolution 1280x720 --frames 128 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing
  --pipeline-sync --capture-linear build/f16-check/t19/cull-classes/engine.pfm --capture-linear-frame 127 --capture-linear-signal hdr
  --report build/f16-check/t19/cull-classes/report.json`
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (+ the two graph debug flags, 9 min).
Timebox and fallback: N/A (fixed-function facing and one fragment branch).
Out of this ticket: back-to-front ordering itself (11); the indexed draw (13); rays against double-sided blended instances (18a);
raster-transport faces of closed glass (26, 27); particles (camera-facing, 33).

Round 1 changes: B1/A2 (one stream with culling off, back faces discarded in the fragment; the per-class draws, the class-major
measurement and the former proposed additions are removed; `cull-mixed-overflow` becomes an OIT-5 gate that a class-major submission
would fail), M4 (OIT-1's decision-12 control evaluated on the cube, where it can fail; `cull-mirrored` = facing test without the
mirrored flip), M3 (OVF-1 unlit form), OIT-2 removed from this ticket (the rig's instances have distinct sort keys, so no order can be
permuted; OIT-2 stays with 09b's tied planes), m5 (blocked by 09b, not 09), unlit opaque materials in `cull-classes` (same resolve
module as its `/bg=1` twin), M2/A6, N2, A11, N17 (01, 04).
