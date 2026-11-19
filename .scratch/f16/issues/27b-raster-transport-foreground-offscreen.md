# 27b: Raster transport: foreground test and off-screen fallback (RAS-1, RAS-5)
Roadmap: F16.2   Blocked by: 27 — the exit point whose projection is tested here; 23b — the opaque depth copy this ticket reads (the
only owner, A8); 01, 04 — GPU lock, baselines, band tool, runner; 22 — the activation script and `--material-toggle-every` (runtime
activation column)   Blocks: 28, 29, 43, 45
Status: ready (round 1 corrected). Split out of ticket 27.

Objective: the raster transport of a volume surface uses the unrefracted sample when the refracted texel belongs to an opaque surface in
front of the fragment, and the declared environment with an edge fade when the exit point leaves the screen; RAS-5 holds on
`ras-offscreen` and RAS-1 on `ras-foreground`, in the meshlet and the forced indexed-overflow paths.

Contracts touched:
- Depth source: the "Opaque depth copy" of ticket 23b (R32Float, raw reverse-Z, the final scene depth after the overflow fallback; the
  Hi-Z is not a substitute: half resolution, farthest of 2×2, built before the overflow geometry, `shaders/hiz.metal:36-50`,
  `src/platform/metal/mesh_renderer.cpp:564-575`). This ticket creates no copy: the Transparency pass declares `read(depthCopy_->texture(),
  ShaderRead, StageFragment)` while the copy is present, and sets the consumer bit `OpaqueDepthCopy::RasterVolume` (ticket 23b) while at
  least one live instance on the raster transport references a material with the volume feature (counted per referencing instance next
  to ticket 24's `rasterTransportInstances_`, A7 / m5: `rasterVolumeInstances()` in `src/renderer/scene_store.h:162-178`, evaluated at
  `setInstance`, `src/renderer/scene_store.cpp:758-768`, and on library edits). Thin-walled-only scenes keep the pyramid alone. While the
  copy is requested but not yet ready (23b's pipeline compiling), volume fragments are deferred with the rest of the draw (the serving
  rule of ticket 22: a transparent draw waits for its inputs), so no frame uses a missing depth.
- `src/renderer/raster_transport_math.h`: `rasterTransportEdgeWeight(u, v, clipW)` = 0 when `clipW <= 1e-6`, else `clamp(min(u, 1 - u, v,
  1 - v) / 0.05, 0, 1)`; `rasterTransportInFront(depthSample, depthFragment)` = `depthSample * (1 - 1e-3) > depthFragment` (reverse-Z:
  larger is nearer; with the infinite projection `z_view = near / depth` this is `z_sample < z_fragment * (1 - 1e-3)`, step 5 of ticket
  25: the margin of decision 07 item 4 read as relative, see Proposed additions). Doctests: the S5 table of ticket 25 and the depth
  relation for near = 0.05 (`src/app/engine.cpp:432`).
- `shaders/raster_transport.h` and `transparencyShade` (volume fragments only; thin-walled fragments never enter): (1) `uv_r` from ticket
  27; (2) on screen, `texel = uint2(uv_r * float2(regionWidth, regionHeight))` (integer pixels of the active region,
  `GPUTransparencyParams::regionWidth/Height`, the rule of `shaders/reflection_common.h:249-250`), and `rasterTransportInFront(copy.read(texel).x,
  in.position.z)` → `uv_r = uv_0`, weight 1; (3) `w = rasterTransportEdgeWeight(...)`; `bgR = w * pyramid.sample(clamp(uv_r, 0, 1), lod) +
  (1 - w) * L_env`, with `L_env` the radiance `shadeSurface` uses for the same term (`physicalGI ? environment : hemisphere(direction)`,
  `shaders/material_shading.h:1279`), `direction` the refracted direction; the fragment receives `environment` and `physicalGI` as ticket
  14 passes them (`GPUTransparencyParams::environment`, offset 96).
- Pipelines: none new (the Transparency fragments change code only; their archive entries are re-harvested with `--constant 28`).
- Report: none new (`opaque_depth_bytes` is 23b's). Support table: unchanged entry id
  `offscreen_exit_uses_declared_environment_with_edge_fade` (ticket 03); the foreground rule and the numbers (0.05 of the screen dimension,
  1e-3 relative) are added to the support-entry text by ticket 03 (m10).
- Consumers: ticket 28 (path length from the same copy), ticket 29 (per-channel exit points).

Fixture (ticket 25b): `ras-foreground` (slab 1.6 × 1.2 × 0.1 m at (0, 1, 0), yaw 40 degrees, 0.5 m world thickness, ior 1.5, roughness
0.15; opaque emissive post 0.15 × 1.6 × 0.15 m of radiance 4.0 at (0.2, 1, 1.0); 2.0 / 1.0 checker at z = -3) and `ras-offscreen` (slab
2.0 × 1.6 × 0.05 m at (3.2, 1.0, -0.3), yaw -105 degrees, 2.0 m world thickness, ior 1.5, roughness 0; wide checker: cells of 0.8 m,
x in [-9.6, 9.6], y in [-2.4, 10.4], so the right screen edge shows radiance 2.0 or 1.0 and never the environment). Environment 0.5, no
light, camera (0, 1, 4) → (0, 1, 0), fov_y 60 degrees, 1280×720, 8 frames, capture frame 7, seed 1, engine arguments of 25b. Added here:
`ras-volume-toggle` = `ras-volume-slab` with `--transmission auto --rt off` whose slab-0 material flips OPAQUE ↔ BLEND every 20 frames
(`--material-toggle-every 20`, ticket 22): a BLEND transmissive material is on the raster transport, an OPAQUE one is F15 glass, so the
copy appears and disappears. Pre-measurement assertions by the reference (no engine image involved): `ras-offscreen` has >= 5 000 ROI
pixels with an off-screen exit point and >= 2 000 in the fade band; `ras-foreground` has >= 1 500 ROI pixels whose refracted texel is on
the post.

F16 path matrix:
- meshlet: RAS-5 on `ras-offscreen@fallback`; RAS-1 on `ras-foreground@model`.
- indexed overflow: both rigs + `--debug-meshlets 1 --debug-meshlets-corrupt count`: same thresholds. This is the column the depth copy
  exists for (with the Hi-Z the post would be missing from the depth in an overflow frame).
- forced Apple9: both rigs, `--force-family apple9 --pipeline-sync`: 0 ULP against native (no preset-dependent pass, N2).
- `--rt on/off`: gates at `--rt off`; `ras-foreground@rt`: RAS-1 thresholds with that run's `opaque` capture.
- reconstruction: native = gates. MetalFX temporal: N/A — raster glass is not tested under MetalFX temporal (directive N10). MetalFX
  denoised: N/A — `--transmission raster` refused there (A6).
- fog/atmosphere/clouds: `ras-offscreen@atmosphere` (`--atmosphere on`): `L_env` stays the declared constant environment while the
  pyramid holds the sky: the seam between sample and fallback is measured and published (declared: the fallback is not the sky), no gate.
- mirrored instances: `ras-foreground@mirrored`: 0 px against the rig.
- runtime activation: `ras-volume-toggle` through `tools/f16_activation_check.sh` (ticket 22): the copy and the pyramid appear with one
  graph compile per flip, `hitches 0`, deferred draws counted, `opaque_depth_bytes` alternates (allocation is a graph transient: no
  `GPU allocations` in measured frames).
- partial render: N/A. async-compute and graph-transients: both rigs with each flag, 0 ULP.
- scenes without the feature: `opaque_depth_bytes == 0` on thin-walled rigs; the thin-walled rigs of ticket 26 are 0 ULP against ticket
  27 (no depth read, weight 1).

Reference: `tools/f16_raster_reference.py render` (ticket 25, steps 4, 5 and 7; controls `no-foreground-test`, `edge-clamp`, `lod-zero`);
the foreground depth of the reference comes from its own ray cast; the engine's `opaque-depth` capture (ticket 23b: raw reverse-Z,
converted by the tool) is compared with it as a cross-check (every ROI pixel, relative 1e-5). Deterministic.

Gates (decision 12, verbatim; frozen):
- [ ] RAS-5 missing background — reference: the declared fallback (environment along the refracted direction, edge fade); metric: `e`
      over pixels whose exit point is off screen; threshold: p99 <= 2 % — negative control: fallback replaced by edge clamping
      (`edge-clamp`; expected: the clamped sample is 2.0 or 1.0 against the environment 0.5, an error of 100 % or more on every ROI pixel).
      Keys `ras-offscreen@fallback`, `ras-offscreen@overflow`.
- [ ] RAS-1 model — reference: independent Python implementation of the declared model applied to the engine's opaque capture and its
      own pyramid; metric: `e` over the glass mask minus a 2-pixel band; threshold: mean <= 0.5 %, p99 <= 2 % — negative control: level
      of detail forced to 0 on a rough fixture (`ras-foreground`, roughness 0.15, level of detail 1.18). Keys `ras-foreground@model`,
      `ras-foreground@overflow`.
Ticket-specific acceptance:
- [ ] `ras-foreground@model` with the reference control `no-foreground-test` exceeds the RAS-1 bound (proposed extra control, 25b).
- [ ] `ras-offscreen@model` (RAS-1 metric over the whole mask, fade band included): reported; gated only if the planner accepts
      `edge-clamp` as its control (25b proposal).
- [ ] `opaque-depth` capture equals the reference's ray-cast depth (relative 1e-5) on `ras-foreground`, in the meshlet run and in the
      forced-overflow run.

Feasibility: RAS-5: on the ROI both sides evaluate `R + T * L_env` in closed form (no pyramid tap, w = 0): float32 against double. The
classification "off screen" is made by the reference; a pixel within float error of the edge has w near 0 on both sides (the weight is
continuous), so no pixel flips. RAS-1 on `ras-foreground`: the decision is a depth comparison with a 1e-3 relative margin while the post
is at half the slab's depth: no pixel is near the threshold except on the post's silhouette in the refracted image, where a texel-level
disagreement moves the sample between two valid colours; that set is about one pixel wide along 1.6 m (250 px): below 1 % of the mask,
inside p99 only if it stays under 1 % — the pre-measurement counts it and the rig is widened (larger slab) if it does not.

Identity: 0 px on every existing check; 0 ULP on the thin-walled rigs and on `ras-absorption` against ticket 27 (uniform backdrop,
on-screen exit points far from the edges: weight exactly 1, no foreground). `ras-volume-slab` may change where exit points fall in the
fade band: asserted by the reference to be none. Resolve module: exact (opaque side), fast (transparent fragments).
Determinism: bit-reproducible with `--rt off`.
Cost: per volume fragment one depth read and a few scalar operations (estimate below 0.02 ms per full-screen-equivalent at 1080p); the
copy's own cost and memory are ticket 23b's row of decision 13 (<= 0.05 ms, <= 8 MiB), the pyramid's its own row (<= 0.50 ms, <= 24 MiB):
no combined row. D2 band: `tools/f16_band.py` at its default once (no code Sponza runs). No GPU struct growth.

Commands (GPU lock `python3 tools/gpu_lock.py`; every capture `--pipeline-sync`, `fallbackDraws == 0`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure`; `cmake --build build/linux --target
  metal_syntax_check`.
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run --expect green
  --only ras-offscreen@fallback --only ras-foreground@model --only ras-offscreen@overflow --only ras-foreground@overflow --only
  ras-volume-slab@model --only ras-absorption --only ras-thin-rough@model --out build/f16-check` (about 2 min GPU), then `@apple9 @rt
  @mirrored @async @transients`.
- depth cross-check: the rig once more with `--capture-linear-signal opaque-depth`; `python3 -I tools/f16_raster_reference.py render
  SNAPSHOT --compare-depth depth.pfm`.
- `bash tools/f16_activation_check.sh build/release ras-volume-toggle` (ticket 22's script; about 2 min).
- archive (ticket 23 recipe, `--constant 28`); `tools/archive_check.sh`, `tools/hitch_check.sh`; `python3 tools/gpu_lock.py
  tools/visual_check.sh build/release build/reference-f16-base` (three modes); `python3 -I tools/f16_band.py run --out
  build/f16-band/t27b --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`. Battery pacing between blocks.

Timebox and fallback: 1 day. No fallback for the depth source (23b owns it; the Hi-Z is excluded by the spec). If the foreground
silhouette set exceeds 1 % of the mask, the rig is widened before measurement (never the threshold).

Out of this ticket: the depth copy itself (23b); liquids' path length from the same copy (28); dispersion (29); particles' soft fade and
collision (34, 35b read the same copy); probes as the fallback radiance (candidate; decision 06 excludes probes on transparent fragments).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` (auto) and Sponza D2 have no raster-transport
volume material: the consumer bit is never set, the copy is absent, 0 px, 0 ms.

## Proposed additions (for the planner)
- Controls `no-foreground-test` (RAS-1 on `ras-foreground`) and `edge-clamp` (RAS-1 on `ras-offscreen`).
- Decision 07 item 4 wording: the 1e-3 foreground margin is relative to the fragment's view depth (`z_s < z_f (1 - 1e-3)`), as tickets 25
  and 27b implement it; item 5: the edge band lies inside the screen (ticket 25's proposal, m18).
- Ticket 03 (m10): the `rasterTransport` support entry text names the foreground margin (1e-3 relative), the 0.05 edge band and the
  back-face rule of volume boundaries; ticket 22 accepts `ras-volume-toggle` in its toggle scenario list.

## Round 1 changes
B1 / A8 (no own copy, kernel or pass: reads 23b's copy at `StageFragment` and sets the `RasterVolume` consumer bit; capture and report
field are 23b's; the 29.0 MiB budget finding dropped: decision 13 has a separate copy row), M5 / N12 (capture name only), M2 / N10 (no
MetalFX-temporal test), m4 (23b in the header, N17: 01, 04, 22 too), m5 (presence per referencing instance), m10 (support text routed to
03), m18 (fade on on-screen samples routed to decision 07).
