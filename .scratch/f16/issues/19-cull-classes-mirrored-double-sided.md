# 19: Cull classes, mirrored instances and double-sided blended surfaces
Roadmap: F16.1   Blocked by: 09 — the transparent draws and the unlit fragment; the lit part (`cull-lit`) also needs 14   Blocks: 43
Status: ready (not started); about one agent-day. The unlit part can start when 09 lands, `cull-lit` when 14a lands.

Names by role as in ticket 14 (`TransparencyPasses`, `shaders/transparency.metal`, `tools/f16_check.py`, `tools/f16_reference.py`
(ticket 05), `$SCN`, `--debug-transparency-corrupt`).

Objective: blended instances of the three F5 cull classes are drawn with the right faces and shaded on the right side: class Back
shows front faces only, class BackMirrored (negative-determinant instance) shows the same faces as its unmirrored twin and shades them with
the same side and tangent handedness, class None (double-sided material) shows both faces in one fragment stream with the back face lit through the
flipped normal. Verified by OIT-1 / OIT-2 on `cull-classes` and by LIT-1 on `cull-lit`.

Contracts touched:
- Class of an instance: `src/renderer/scene_store.cpp:563-576` (`:574`: double-sided -> None, negative determinant -> BackMirrored,
  else Back), enum `src/renderer/scene_extract.h:15-20`, GPU twin `slotClass` (`shaders/meshlet.metal:48-51`). Unchanged; a library
  edit that flips `doubleSided` already rebuilds the store (`scene_store.cpp:1114-1118`).
- Transparent draws (tickets 08 / 09): the transparent candidate list keeps one range per class (pattern of the opaque list:
  `candidateClass`, `meshlet.metal:214`, ranges `MB_RANGES`, `src/renderer/meshlet_layout.h:94`) and `TransparencyPasses` issues three
  indirect mesh draws with the F5 states of `src/platform/metal/mesh_renderer.cpp:707-751`: winding counter-clockwise for all;
  Back -> `CullModeBack`, BackMirrored -> `CullModeFront`, None -> `CullModeNone` (`:724-726`); the encoder is left at Metal's
  defaults (`:751`). This ticket verifies it and fixes what the fixtures expose; if 09 already draws so, the code change is the
  negative-control switch and the fixtures.
- Shading side: `front = in.frontFacing != (in.mirrored != 0)` (`shaders/material_shading.h:938`) with `[[front_facing]]` and the
  `mirrored` varying of `meshlet_mesh` (`meshlet.metal:518`); tangent handedness of mirrored instances is folded into `tangent.w`
  by the mesh stage (`meshlet.metal:514-515`). The unlit fragment of 09 does not depend on facing.
- Submission order (finding F10): three per-class draws make the order **class-major** (all Back, then BackMirrored, then None),
  while decision 02 item 4 promises "back to front by instance" across the pass. Within 4 fragments per pixel the image does not
  depend on it (OIT-2); beyond, a scene that mixes classes in one pixel is sorted only inside each class. This ticket implements
  the spec ("Cull classes follow F5") and measures the consequence on `cull-mixed-overflow`; the alternative is under Proposed
  additions.
- RT twin (ticket 18): double-sided -> instance option 1 (`shaders/rt_scene.metal:69`); nothing to add here.
- No new pipeline descriptor (cull mode and winding are encoder state), no archive change, no graph change, nothing in the graph
  key.

F16 path matrix:
- meshlet: gated fixtures. indexed overflow: the F5 ICB has three fixed ranges per cull class with the state set by the CPU
  (CLAUDE.md, GPU scene rules); forced overflow capture of `cull-classes` against the meshlet capture (ticket 13's judgement).
- forced Apple9: `cull-classes` and `cull-lit` with `--force-family apple9 --pipeline-sync`, same gates.
- `--rt on/off`: gate at `--rt off`; `cull-lit` rerun with `--rt on --shadows rt` once 15a is merged (LIT-2 thresholds; the ray
  origin uses the derivative normal oriented by the sun, independent of winding).
- reconstruction: native = gate; MetalFX temporal: N/A — no reconstruction input depends on the cull class (ticket 20 covers the
  mode); MetalFX denoised: N/A, same reason.
- fog / atmosphere / clouds: N/A — fog depends on pixel and depth only (ticket 17).
- mirrored instances: this ticket.
- runtime activation: a material edit that flips `doubleSided` on a blended material: `cull-classes` variant with
  `--material-toggle-every 30` on Q5's material must show Q5 appear and disappear without a validation message (ticket 22 judges
  the hitch).
- partial render: N/A — no imageblock change. async-compute and graph-transients: `cull-classes` with each flag = plain, 0 ULP.
- scenes without the feature: nothing changes (no code outside the pass): `visual_check` 0 px.

Fixtures (1280×720, 128 frames, capture frame 127, fixed timestep, seed 1, static, `--upscaler native`; opaque floor y = 0, 16×16 m,
base 0.5, and opaque back wall z = −3, 16×6 m, base 0.4):
- `cull-classes` (unlit, flags of ticket 09's fixtures): six quads 1×1 m at y = 1.2, z = 0, KHR_materials_unlit, BLEND, alpha 0.5,
  no texture, colour k: Q1 x = −3.75 single-sided, normal +z (towards the camera); Q2 x = −2.25 single-sided, normal −z; Q3
  x = −0.75 single-sided, normal +z, instance scale (−1, 1, 1); Q4 x = 0.75 single-sided, normal −z, scale (−1, 1, 1); Q5 x = 2.25
  double-sided, normal −z; Q6 x = 3.75 double-sided, normal +z. Colours (0.9, 0.2, 0.1), (0.1, 0.9, 0.2), (0.1, 0.3, 0.9),
  (0.9, 0.8, 0.1), (0.8, 0.1, 0.8), (0.1, 0.8, 0.8). Plus a closed unit cube, double-sided, colour (0.6, 0.6, 0.6), alpha 0.5, centred
  (0, 2.8, 0), rotated yaw 30° pitch 20° (two fragments per pixel in one stream). Camera (0, 1.8, 7) -> (0, 1.8, 0), fovY 60°.
  Expected visible quads: Q1, Q3, Q5, Q6. Seven submission orders as in OIT-2.
- `cull-lit-opaque` / `cull-lit-alpha1` (flags of LIT-1, ticket 14): three quads 1.5×1.5 m at y = 1.2, z = 0, base 0.8, roughness 0.5,
  metallic 0, a constant tangent-space normal texture (0.3, 0.2, 0.93) (constant: independent of texture derivatives): L1 x = −2
  single-sided facing +z; L2 x = 0 the same with scale (−1, 1, 1); L3 x = 2 double-sided facing −z (seen from the back). Sun
  irradiance 3.0, towards the sun normalize(0.4, 0.5, 0.77); point light (2, 1.2, −1.5) (behind L3), intensity 15, range 8. Camera
  (0, 1.2, 5) -> (0, 1.2, 0), fovY 60°. `-alpha1`: BLEND alpha 1; `-opaque`: OPAQUE.
- `cull-mixed-overflow` (reported): six coincident-centre quads 2×2 m at z = 0, −0.1, …, −0.5, alpha 0.5, unlit, alternately
  single-sided and double-sided (three in class Back, three in class None), colours as above; same camera as `cull-classes`.

Reference: `cull-classes`: `tools/f16_reference.py` (ticket 05) with the analytic quads and cube faces in world space; a face of a
single-sided material is kept when its **authored** outward normal (mesh normal through the inverse-transpose of the instance
matrix) faces the camera, both faces otherwise; composited back to front over the opaque capture. `cull-lit`: the engine's own
opaque path (`-opaque`, LIT-1 configuration of ticket 14), which has handled the three classes since F5 (`tests/test_procedural.cpp`
and the mirrored batches of the opaque path). Noise: none. Bands: depth-tie band 1e-5 relative (OIT-1), 1-pixel silhouette (LIT-1).

Gates (decision 12, frozen):
- [ ] OIT-1 on `cull-classes`: `e` over pixels with 1..K fragments, depth-tie band excluded: p99 <= 0.3 %, max <= 0.5 % — negative
      controls: reference composited in submission order (decision 12), and `--debug-transparency-corrupt cull-mirrored` (class
      BackMirrored drawn with `CullModeBack`): Q3 disappears and Q4 appears, `e` about 100 % on both, must exceed max 0.5 %.
- [ ] OIT-2 on `cull-classes`: the 7 submission orders, 0 ULP between any two — negative control: one fragment drawn twice in one
      order (must differ).
- [ ] LIT-1 on `cull-lit`: `e` over the surface mask minus a 1-pixel silhouette band: p99 <= 1 %, max <= 3 % — negative controls:
      sun term dropped (decision 12), and the `mirrored` varying forced to 0 in the fragment: L2 is shaded with the flipped normal
      (dark), must exceed max 3 %.
Ticket acceptance:
- [ ] the report of `cull-classes` shows three transparent draws with non-empty ranges (one per class) and no draw for an empty
      range in a variant without mirrored instances.
- [ ] `cull-mixed-overflow`: overflow-pixel count equals the reference count (OIT-3 form) and the error against the sorted
      reference is reported next to the same fixture drawn with every quad in one class (the cost of class-major order).

Feasibility: face selection is fixed-function state already validated on the opaque path; the transparent draws reuse the states
and the candidate ranges, so the only new element is which list feeds which draw. Unlit quads are constant colour: OIT-1's bound
was met by the spike on full-screen planes (0.0012–0.0022 absolute, decision 02). `cull-lit` differs from ticket 14's fixture only
by facing and mirroring, which enter the fragment and the resolve through the same expression (`material_shading.h:938`). L2
carries a tangent-space normal texture so that a wrong handedness on the mirrored instance changes the lit result (the opaque
reference folds the same sign into `tangent.w`).

Identity: scenes without blended materials 0 px (visual_check, F13/F14 corpus, f15_check); ticket 09's and 14's fixtures 0 ULP
against their captures before this ticket. Module: base. Determinism: bit-reproducible; within K the image is independent of the
order (OIT-2).
Cost: no shader work added; three draws instead of one cost at most two extra indirect draws per frame (a few microseconds of
encoding, nothing on the GPU when a range is empty — an empty range must issue no draw). Budget: inside "Transparency pass present"
(<= 0.40 ms, decision 13). No memory, no struct growth. D2 band: not applicable (no code Sponza runs changes; pass absent).
Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`, one GPU process, every capture `--pipeline-sync`):
- `cmake --build build/release && ctest --test-dir build/release --output-on-failure` (about 5 min CPU)
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --only cull-classes --only cull-lit
  --only cull-mixed-overflow --out build/f16-check --expect green` (7 orders + 3 controls + 2 + 2 captures, about 4 min GPU)
- one capture: `build/release/phosphor $SCN cull-classes --render-path visibility --geometry-path mesh --rt off --shadows off
  --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720
  --frames 128 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --capture-linear
  build/f16-check/cull-classes/engine.pfm --capture-linear-frame 127 --capture-linear-signal hdr --report
  build/f16-check/cull-classes/report.json`
- validation: the same command with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 --frames 8 --no-pipeline-archive` (redundant state
  is rejected by the layer); `tools/visual_check.sh build build/reference` (+ the two graph debug flags).
Timebox and fallback: N/A (state the engine already uses).
Out of this ticket: back-to-front ordering of candidates (11), the indexed entry (13), rays against double-sided blended
instances (18), raster-transport faces of closed glass (26, 27), particles (camera-facing, 33).

Proposed additions (for the planner):
1. Decide the order contract across cull classes: (a) keep three per-class draws and declare "back to front within a cull class"
   in decision 02 and the support table, or (b) one draw with culling off and the face of a single-sided material rejected in the
   fragment (`discard_fragment` leaves the rows unchanged: F16-S2), which restores one global order at the cost of shading-free
   fragments for back faces. (b) changes tickets 08, 09, 11 and 13.
2. A gate for `cull-mixed-overflow` if (a) is kept (OIT-5 is defined for a sorted stream only).
