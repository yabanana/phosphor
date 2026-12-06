# 27b: Raster transport: foreground test and off-screen fallback (RAS-1, RAS-5)
Roadmap: F16.2   Blocked by: 27 — the exit point whose projection is tested here and the rig `ras-volume-slab` the toggle rig is built on;
23b — the opaque depth copy this ticket reads (the only owner, A8) and its consumer mask; 25 / 25b — the reference (steps 5, 7; controls
`no-foreground-test`, `edge-clamp`, `lod-zero`), the common engine arguments, the `wide checker` backdrop and the variant suffixes; 04 —
bench class, runner, `tools/f16_activation_check.sh` with the toggle event and the `--material-toggle-every` acceptance list (directive
R26: the edge 27b ← 22 is removed); 02 — the slot `TF_TEX_OPAQUE_DEPTH` (texture 8) this ticket binds and `GPUTransparencyParams::
regionWidth` / `regionHeight` / `environment` it reads (review m7); 01a — GPU lock, band tool; 01b — baselines (`build/reference-f16-base`,
`build/f16-base/phosphor`)   Blocks: 28, 29, 43, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: 8c218ba2, 27b1 686e5d27; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): RAS-5 1/1 (1/1), RAS-1 4/4 (4/4), 19/19 keys including `ras-foreground@emitter` (roi 41 178 px, p99 0.00256 against floor 0.0738, control fails); 18.27b1.c5 / c8, 18.27b.h9, 22.27b1.c3 / c4, 22.27c.e2 / e3 and 7.27b.h6 PASS; the pre-27b / pre-27c marker identity runs 18.27b.h3 / h4 and 18.27c.g1 / g2 / h1 / h2 FAIL (pre-F3 marker class), 27c case (iv) uncovered, patched-control items 26.27b.f1 / 26.27b1.b not run; PARTIAL: per-merge identity not demonstrated. Planning status before writing: ready (round 3 corrected). Split out of ticket 27.

Objective: the raster transport of a volume surface uses the unrefracted sample when the refracted texel belongs to an opaque surface in
front of the fragment (relative margin 1e-3 of the fragment's view depth), and the declared environment with an edge fade inside the
screen when the exit point leaves it (decision 07 items 4 and 5 as ratified by directive R17); RAS-5 holds on `ras-offscreen`, RAS-1 on
`ras-foreground` (frozen control `no-foreground-test`) and on `ras-offscreen` (frozen control `edge-clamp`), and the same keys in the
forced indexed-overflow path once 13b's indexed transparent draw exists.

Contracts touched:
- Depth source: the "Opaque depth copy" of ticket 23b (R32Float, raw reverse-Z, the final scene depth after the overflow fallback; the
  Hi-Z is not a substitute: half resolution, farthest of 2×2, built before the overflow geometry, `shaders/hiz.metal:36-50`,
  `src/platform/metal/mesh_renderer.cpp:564-575`). This ticket creates no copy: the Transparency pass declares `read(depthCopy_->texture(),
  ShaderRead, StageFragment)` while the copy is present (texture `TF_TEX_OPAQUE_DEPTH`, texture 8 of ticket 02's tables), and sets the
  consumer bit `OpaqueDepthCopy::RasterVolume` (ticket 23b) while at least one live instance on the raster transport references a material
  with the volume feature (counted per referencing instance next to ticket 24's `rasterTransportInstances_`, A7 / m5:
  `rasterVolumeInstances()` in `src/renderer/scene_store.h:162-178`, evaluated at `setInstance`, `src/renderer/scene_store.cpp:758-768`,
  and on library edits). Thin-walled-only scenes keep the pyramid alone.
- Serving rule with the copy (directive R20, 23b's interim rule): a draw whose pipeline reads the copy (volume raster transport) is encoded
  only while the copy is present (23b: consumer requested and pipeline final) and the pyramid is present (26); otherwise it is skipped and
  counted in `transparency.deferred_draws` (03), and the copy's own missing frames are counted by 23b in
  `transparency.opaque_depth_deferred_frames_total`. No frame uses a missing depth.
- `src/renderer/raster_transport_math.h`: `rasterTransportEdgeWeight(u, v, clipW)` = 0 when `clipW <= 1e-6`, else `clamp(min(u, 1 - u, v,
  1 - v) / 0.05, 0, 1)` (the band inside the screen, R17); `rasterTransportInFront(depthSample, depthFragment)` = `depthSample * (1 -
  1e-3) > depthFragment` (reverse-Z: larger is nearer; with the infinite projection `z_view = near / depth` this is `z_sample < z_fragment *
  (1 - 1e-3)`, step 5 of ticket 25: the relative margin ratified by R17). Doctests: the S5 table of ticket 25 and the depth relation for
  near = 0.05 (`src/app/engine.cpp:432`).
- `shaders/raster_transport.h` and the raster branch of `transparencyRow` (volume fragments only; thin-walled fragments never enter): (1)
  `uv_r` from ticket 27; (2) on screen, `texel = uint2(uv_r * float2(regionWidth, regionHeight))` (integer pixels of the active region,
  `GPUTransparencyParams::regionWidth/Height`, the rule of `shaders/reflection_common.h:249-250`), and
  `rasterTransportInFront(copy.read(texel).x, in.position.z)` → `uv_r = uv_0` and `w = 1` (ONE rule with ticket 25 step 7, review m9: the
  unrefracted sample is the fragment's own pixel, which always exists, exactly as for a thin-walled fragment; the edge weight is NOT
  recomputed on `uv_0`, so a foreground pixel within 0.05 of the screen edge keeps the pyramid sample); (3) otherwise (no foreground hit,
  or the exit point off screen / behind the camera, where no foreground test is made) `w = rasterTransportEdgeWeight(uv_r, clip.w)`; `bgR =
  w * pyramid.sample(clamp(uv_r, 0, 1), lod) + (1 - w) * L_env`, with `L_env` the radiance `shadeSurface` uses for the same term
  (`physicalGI ? environment : hemisphere(direction)`, `shaders/material_shading.h:1279`), `direction` the refracted direction; the
  fragment receives `environment` and `physicalGI` as ticket 14a passes them (`GPUTransparencyParams::environment`, offset 96;
  `TRANSPARENCY_PARAM_PHYSICAL_GI`, set in this configuration because the common arguments create the lighting modules, 25b).
- Pipelines: none new (the Transparency fragments change code only; their archive entries are re-harvested with `--constant 28`).
- Report: none new (`opaque_depth_bytes`, `opaque_depth_deferred_frames_total` are 23b's). Support ids of 03's `rasterTransport` entry
  verified here, verbatim: `foreground_test_relative_view_depth_margin_0_001` and
  `offscreen_exit_uses_declared_environment_edge_fade_0_05_inside_screen` (both renamed by 03 for R17).
- Bench and runner (rigs moved here from 25b, glass review m14; a rig lands with its gate): `ras-foreground`, `ras-offscreen`,
  `ras-volume-toggle` in the validation bench (doctest against the runner), keys in `tools/f16_check.py`, red first.
- Consumers: ticket 28 (path length from the same copy), ticket 29 (per-channel exit points).

Fixture (25b's common engine arguments `--render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off
--reflections off --ao off --lighting-denoise custom --specular-ms on --post --upscaler native --transmission raster --pipeline-sync`;
declared environment 0.5, no analytic light, camera (0, 1, 4) → (0, 1, 0), fov_y 60 degrees, 1280×720, 8 frames, capture frame 7, seed 1):
- `ras-foreground`: one slab (cube scaled (1.6, 1.2, 0.1)), centre (0, 1, 0), yaw 40 degrees, thicknessFactor 5 (0.5 m world), ior 1.5,
  roughness 0.15 (lod 1.18), white, t 1, alphaMode OPAQUE; an opaque emissive post (box 0.15 × 1.6 × 0.15 m, radiance 4.0) centred at
  (0.2, 1, 1.0), between the camera and the slab; 25b's `checker` backdrop.
- `ras-offscreen`: one slab (cube scaled (2.0, 1.6, 0.05)), centre (3.2, 1.0, -0.3), yaw -105 degrees (visible face normal
  (-0.966, 0, -0.259), incidence about 68 degrees), thicknessFactor 40 (2.0 m world), ior 1.5, roughness 0, white, alphaMode OPAQUE;
  backdrop = 25b's `wide checker` (cells of 0.8 m, x in [-9.6, 9.6], y in [-2.4, 10.4], radiance 2.0 / 1.0), so that the right screen edge
  never shows the environment (else the `edge-clamp` control would pass).
- `ras-volume-toggle` = 27's `ras-volume-slab` run with `--transmission auto --rt off`, whose slab-0 material is an **entity** material
  (ECS `MaterialComponent`, mutable access; the toggle target listed for this rig: "an entity material, slab 0, OPAQUE ↔ BLEND
  transmissive", directive R15) flipping OPAQUE ↔ BLEND every 20 frames (`--material-toggle-every 20`): a BLEND transmissive material is on
  the raster transport (alpha 1 here), an OPAQUE one is F15 glass in the visibility buffer, so the copy and the pyramid appear and
  disappear; the BLEND edit passes 06's gate (directive R7).
- Pre-measurement assertions by the reference (no engine image involved): `ras-offscreen` has >= 5 000 ROI pixels with an off-screen exit
  point and >= 2 000 in the fade band; `ras-foreground` has >= 1 500 ROI pixels whose refracted texel is on the post, and its foreground
  silhouette set (pixels whose refracted texel is within one texel of the post's edge) is below 1 % of the mask; `ras-volume-slab` has no
  exit point in the fade band (so 27's key is unchanged by this ticket).

F16 path matrix:
- meshlet: RAS-5 on `ras-offscreen@fallback`; RAS-1 on `ras-foreground@model` and `ras-offscreen@model`.
- indexed overflow: `ras-offscreen@overflow`, `ras-foreground@overflow` (`--debug-meshlets 1 --debug-meshlets-corrupt count`): same
  thresholds. This is the column the depth copy exists for (with the Hi-Z the post would be missing from the depth in an overflow frame).
  The keys use 04's `--variant overflow` switch (directive S5) and need 13b's indexed TRANSPARENT draw: registered with `pending: "13b"`,
  run by whichever of 13b / 27b lands second (R5).
- forced Apple9: both rigs, `--force-family apple9 --pipeline-sync`: RAS-1 / RAS-5 against the reference fed with the Apple9 run's own
  `opaque` capture (custom denoiser preset-dependent, N2: no native identity asserted).
- `--rt on/off`: gates at `--rt off`; `ras-foreground@rt` (`--rt on --shadows rt --lighting restir --reflections rt`, accepted with `--rt
  on`, `launch_options.cpp:1364,1371-1373`): RAS-1 thresholds with that run's `opaque` capture.
- reconstruction: native = gates. MetalFX temporal: N/A — raster glass is not tested under MetalFX temporal (directive N10). MetalFX
  denoised: N/A — `--transmission raster` refused there (A6).
- fog/atmosphere/clouds: fog — N/A here (directive S12: raster glass under fog is published by 26b / 27 / 28, report-only; this ticket's
  terms add nothing fog-specific). `ras-offscreen@atmosphere` (`--atmosphere on`; accepted without RT): with an atmosphere the declared environment
  IS the atmosphere's environment (`declaredEnvironment` returns `atmosphere->environment()`, `src/app/engine.cpp:96`), so `L_env` is the
  atmosphere's isotropic sky radiance while the pyramid holds the directional sky; the seam between sample and fallback is measured and
  published (declared: the fallback is the isotropic environment, not the sky image), no gate (glass review m2).
- mirrored instances: `ras-foreground@mirrored` (25b's `/mirror=1`, the local mirror `M · S` of the slab, which keeps its world position;
  review m16): 0 px against the rig.
- runtime activation: `ras-volume-toggle` through 04's `tools/f16_activation_check.sh BUILD FRAMES [app args…]` (R26; signature cited
  verbatim, R15): one graph compile per applied flip, plus one when the copy's pipeline becomes final (R20), `hitches 0`, deferred draws and
  held BLEND edits counted (`transparency.deferred_draws`, `held_blend_materials_last`), `opaque_depth_bytes` alternates (the copy is a
  graph transient: no `GPU allocations` in measured frames). Blocked by 04 (toggle event, acceptance list) and 06 (through 24 / 27): run
  here.
- partial render: N/A. async-compute and graph-transients: both rigs with each flag (`@async`, `@transients`), 0 ULP.
- scenes without the feature: `opaque_depth_bytes == 0` on thin-walled rigs; the thin-walled rigs of ticket 26 are 0 ULP against ticket
  27 (no depth read, weight 1); scenes without raster transport, on the visibility path (directive S9): the Sponza D2 command,
  `tools/f15_check.py --run --expect green --only transmission-rtoff` and `tools/f13_f14_check.py --run --only fog-slicing --only
  fog-homogeneous-oracle`: no copy, no pyramid, no Transparency pass in `--dump-graph`, `opaque_depth_bytes == 0`, 0 px against 01b.

Reference: `tools/f16_raster_reference.py render` (ticket 25, steps 4, 5 and 7; controls `no-foreground-test`, `edge-clamp`, `lod-zero`);
the foreground depth of the reference comes from its own ray cast; the engine's `opaque-depth` capture (ticket 23b: raw reverse-Z,
converted by the tool) is compared with it as a cross-check (every ROI pixel, relative 1e-5). Deterministic.

Gates (decision 12, verbatim; frozen; directive R3 for the feature controls):
- [x] RAS-5 missing background — reference: the declared fallback (environment along the refracted direction, edge fade); metric: `e`
      over pixels whose exit point is off screen; threshold: p99 <= 2 % — negative control: fallback replaced by edge clamping
      (`edge-clamp`; expected: the clamped sample is 2.0 or 1.0 against the environment 0.5, an error of 100 % or more on every ROI pixel).
      Keys `ras-offscreen@fallback`, `ras-offscreen@overflow` (pending 13b). — final battery (attempt 6): `ras-offscreen@fallback` met in 18.1 (p99 0.0019 against 2 %, control `edge-clamp` fails); overflow in 18.27b1.c5 (PASS)
- [x] RAS-1 model on the foreground rig — reference: independent Python implementation of the declared model applied to the engine's
      opaque capture and its own pyramid; metric: `e` over the glass mask minus a 2-pixel band; threshold: mean <= 0.5 %, p99 <= 2 % —
      negative controls: level of detail forced to 0 on a rough fixture (`lod-zero` on `ras-foreground`, lod 1.18; glass review m15,
      expected failing value: about a quarter of the mask lies within 3 px of a checker edge (cells of 35.6 px), where the level-1.18
      sample differs from the level-0 sample by 10–40 %: p99 above 10 %, mean about 3 %) and the frozen feature control
      `no-foreground-test` (decision 12: "foreground rig"; expected: >= 1 500 ROI pixels, about 4 % of the mask, take the post's 4.0
      instead of the 1.0 / 2.0 backdrop, errors of 100–300 % there: p99 above 100 %, mean above 4 %). Keys `ras-foreground@model`,
      `ras-foreground@overflow` (pending 13b), `ras-foreground@rt`. — final battery (attempt 6): `ras-foreground@model` and `@rt` met in 18.1 (controls `lod-zero` and `no-foreground-test` fail); overflow in 18.27b1.c5 (PASS)
- [x] RAS-1 model on the off-screen rig (glass review M1: no longer conditional) — the same reference, metric over the whole glass mask
      minus a 2-pixel band (fade band included), threshold mean <= 0.5 %, p99 <= 2 % — negative control: the frozen feature control
      `edge-clamp` (decision 12: "off-screen rig"; expected: the >= 5 000 off-screen pixels err by 100 % or more and the >= 2 000 fade-band
      pixels partly: mean above 10 %, p99 above 100 %). Key `ras-offscreen@model`. (The rig is smooth, so `lod-zero` does not discriminate
      here; decision 12 names `edge-clamp` as this rig's control.) — final battery (attempt 6): `ras-offscreen@model` met in 18.1 (control `edge-clamp` fails)
Ticket-specific acceptance:
- [x] `opaque-depth` capture equals the reference's ray-cast depth (relative 1e-5) on `ras-foreground`, in the meshlet run and (once 13b
      is merged) in the forced-overflow run. — final battery (attempt 6): `ras-foreground@depth` met in 18.1 (relative error over the ROI 1.6e-07 against 1e-5, control `depth-scaled` fails); overflow in 18.27b1.c5 (PASS)
- [ ] red first: before the shader change `ras-foreground@model` fails (the refracted texel on the post is sampled) and
      `ras-offscreen@fallback` fails (the clamped sample is used): the image of the two feature controls. — open at the final battery (attempt 6): no run against a pre-27b build in the battery (the pre-27b marker is pre-F3 and cannot render lit transparency; 18.27b.h3 / h4 FAIL); the feature controls `no-foreground-test` / `edge-clamp` failing on the final binary are the substitute
- [x] the deferral rule (R20): `ras-volume-toggle` without `--pipeline-sync` and with `--no-pipeline-archive`: no frame samples a missing
      copy (no validation message; every frame equals, 0 px, the F15-glass state or a frame with the slab deferred, or the raster state),
      `opaque_depth_deferred_frames_total` and `deferred_draws` > 0. — final battery (attempt 6): `ras-volume-toggle@deferral` and `@activation` met in 18.1 (controls `pipeline-sync` and `no-toggle` fail)

Feasibility: RAS-5: on the ROI both sides evaluate `R + T * L_env` in closed form (no pyramid tap, w = 0): float32 against double. The
classification "off screen" is made by the reference; a pixel within float error of the edge has w near 0 on both sides (the weight is
continuous), so no pixel flips. RAS-1 on `ras-foreground`: the decision is a depth comparison with a 1e-3 relative margin while the post
is at half the slab's depth: no pixel is near the threshold except on the post's silhouette in the refracted image, where a texel-level
disagreement moves the sample between two valid colours; that set is about one pixel wide along 1.6 m (250 px): below 1 % of the mask,
inside p99 only if it stays under 1 % — the pre-measurement counts it and the rig is widened (larger slab) if it does not. RAS-1 on
`ras-offscreen`: the fade weight is continuous and identical in form on both sides; the on-screen part is the RAS-1 case of 27.

Identity: 0 px on every existing check; 0 ULP on the thin-walled rigs and on `ras-absorption` against ticket 27 (uniform backdrop,
on-screen exit points far from the edges: weight exactly 1, no foreground). `ras-volume-slab` unchanged where no exit point falls in the
fade band: asserted by the reference to be none. Resolve module: exact (opaque side), fast (transparent fragments).
Determinism: bit-reproducible with `--rt off`.
Cost: per volume fragment one depth read and a few scalar operations (estimate below 0.02 ms per full-screen-equivalent at 1080p); the
copy's own cost and memory are ticket 23b's row of decision 13 (<= 0.05 ms, <= 8 MiB), the pyramid's its own row (<= 0.50 ms, <= 24 MiB):
no combined row. D2 band: `tools/f16_band.py` at its default once (no code Sponza runs). No GPU struct growth.

Commands (every capture `--pipeline-sync` except the activation runs, `fallbackDraws == 0`; the runners take the GPU lock themselves,
every other GPU run under `python3 tools/gpu_lock.py`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure`; `cmake --build build/linux --target
  metal_syntax_check`.
- red first: `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run --expect
  red --only ras-foreground@model --only ras-offscreen@fallback --out build/f16-check/t27b-red` before the shader change.
- `uv run ... python -I tools/f16_check.py --run --expect green --only ras-offscreen@fallback --only ras-offscreen@model --only
  ras-foreground@model --only ras-volume-slab@model --only ras-absorption --only ras-thin-rough@model --out build/f16-check/t27b` (about 2
  min GPU), then `ras-foreground@apple9 @rt @mirrored @async @transients`, `ras-offscreen@apple9 @async @transients @atmosphere` (and the
  `@overflow` keys when 13b is merged).
- depth cross-check: the rig once more with `--capture-linear-signal opaque-depth`; `python3 -I tools/f16_raster_reference.py render
  SNAPSHOT --compare-depth depth.pfm`.
- `python3 tools/gpu_lock.py tools/f16_activation_check.sh build/release 600 --scene procedural --bench 2 --material-scenario
  ras-volume-toggle --material-toggle-every 20 --render-path visibility --geometry-path mesh --resolution 1280x720 --rt off --shadows off
  --lighting legacy --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native --transmission auto` (about 1
  min); the deferral run: the same app arguments with `--no-pipeline-archive --frames 120 --capture-sequence <dir>` (no `--pipeline-sync`).
- archive (ticket 23 recipe, `--constant 28`); `tools/archive_check.sh`, `tools/hitch_check.sh`; `python3 tools/gpu_lock.py
  tools/visual_check.sh build/release build/reference-f16-base` (three modes); `python3 -I tools/f16_band.py run --out
  build/f16-band/t27b --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`. Battery pacing between blocks.

Timebox and fallback: 1 day. No fallback for the depth source (23b owns it; the Hi-Z is excluded by the spec). If the foreground
silhouette set exceeds 1 % of the mask, the rig is widened before measurement (never the threshold).

Out of this ticket: the depth copy itself (23b); liquids' path length from the same copy (28); dispersion (29); particles' soft fade and
collision (34, 35b read the same copy); probes as the fallback radiance (candidate; decision 06 excludes probes on transparent fragments).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` (auto) and Sponza D2 have no raster-transport
volume material: the consumer bit is never set, the copy is absent, 0 px, 0 ms.

## Round 1 changes
B1 / A8 (no own copy, kernel or pass: reads 23b's copy at `StageFragment` and sets the `RasterVolume` consumer bit; capture and report
field are 23b's; the 29.0 MiB budget finding dropped: decision 13 has a separate copy row), M5 / N12 (capture name only), M2 / N10 (no
MetalFX-temporal test), m4 (23b in the header, N17: 01, 04, 22 too), m5 (presence per referencing instance), m10 (support text routed to
03), m18 (fade on on-screen samples routed to decision 07).

## Round 2 changes
- Glass review M1 / directive R3: `no-foreground-test` (on `ras-foreground@model`) and `edge-clamp` (on `ras-offscreen@model`, now
  gated, no longer "if the planner accepts") are frozen RAS-1 controls with expected values; the proposals are removed.
- Glass review m15: the `lod-zero` control on `ras-foreground` has an expected failing value.
- Glass review m2: with `--atmosphere on`, `L_env` is the atmosphere's environment (`engine.cpp:96`); text corrected.
- Glass review m1 / directive R17: relative margin and the band inside the screen are ratified; 03's renamed support ids cited verbatim.
- Glass review M7 / directives R15, R26: `ras-volume-toggle` declares an entity-material toggle target (slab 0) and runs through 04's
  script with the fixed signature; 22 is no longer a blocker (04 owns the script, the toggle event and the acceptance list; coordinator's
  binding ruling of round 2).
- Glass review B1 / R11: 25b's common arguments; forced Apple9 gated on its own capture (N2). Glass review m14: `ras-foreground` and
  `ras-offscreen` defined here.
- Directive R20: volume draws are encoded only while the copy and the pyramid are present; deferrals counted; a deferral acceptance run.
- Decals review / R5: the `@overflow` keys are `pending: "13b"` and run by whichever of 13b / 27b lands second; 25 / 25b listed; "01"
  split into 01a / 01b. R19: every command checked against `src/core/launch_options.cpp`.

## Round 3 changes
- Review m9: one weight rule with ticket 25 step 7 — when the foreground test replaces `uv_r` by `uv_0`, `w = 1` and the edge weight is not
  recomputed (the own pixel always exists, as for thin-walled fragments); otherwise `w` is the edge weight of the refracted `uv_r`.
- Review m7: 02 added to "Blocked by" (`TF_TEX_OPAQUE_DEPTH`, region and environment words).
- Review m16: `@mirrored` uses 25b's local mirror `M · S`.
- Directive S5: the `@overflow` keys use 04's switch (`pending: "13b"` only for the indexed transparent draw); directive S12: fog column
  stated; directive S9: absence on the visibility path.

