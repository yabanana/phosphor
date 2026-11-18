# 27b: Raster transport: opaque depth, foreground test and off-screen fallback (RAS-1, RAS-5)
Roadmap: F16.2   Blocked by: 27 — the exit point whose projection is tested here; 23 — the pyramid pass that
gains the depth copy   Blocks: 28, 45
Status: ready — written 2026-11-18, nothing built or run. Split out of ticket 27 (index row 27).

Objective: the raster transport of a volume surface uses the unrefracted sample when the refracted texel
belongs to an opaque surface in front of the fragment, and the declared environment with an edge fade when
the exit point leaves the screen; RAS-5 holds on `ras-offscreen` and RAS-1 on `ras-foreground`.

Contracts touched:
- Depth source (FINDING: the spec's pass table gives the Transparency fragment no opaque depth at another
  pixel). The scene depth is the pass's own depth attachment; "final Hi-Z level 0" is half resolution and
  holds the farthest of 2x2 depths (`shaders/hiz.metal:36-50`, `src/renderer/meshlet_cull_math.h:89-94`), and
  it is built before the indexed overflow geometry writes its depth ("Hi-Z final",
  `src/platform/metal/mesh_renderer.cpp:564-575`; the overflow prepass comes later,
  `src/platform/metal/shadow_passes.cpp:594`, and phase A draws no F5 ICB on the visibility path,
  `mesh_renderer.cpp:744`). Therefore: NEW transient "Opaque depth copy", `R32Float`, logical render size,
  written by NEW kernel `opaque_depth_copy` (`shaders/opaque_pyramid.metal`) as one more dispatch of the
  "Opaque colour pyramid" pass (ticket 23): raw reverse-Z depth of `visibility_->depth()`
  (`src/app/engine.cpp:2420`: the depth after every opaque writer), integer reads, no filtering.
  The pass adds `read(depth, ShaderRead, StageDispatch)` and creates / writes the copy; the Transparency
  pass reads it with `read(copy, ShaderRead, StageFragment)`.
- Presence: the copy exists only while a live raster-transport material has the volume feature or
  `MATERIAL_FLAG_SCENE_THICKNESS` (`SceneStore::rasterDepthInUse()`, counted in `setMaterial`,
  `src/renderer/scene_store.cpp:341-353`); thin-walled-only scenes keep the pyramid alone. The bit joins
  `OpaquePyramid::version()` (graph key).
- `src/renderer/raster_transport_math.h`: `rasterTransportEdgeWeight(u, v, clipW)` = 0 when `clipW <= 1e-6`,
  else `clamp(min(u, 1 - u, v, 1 - v) / 0.05, 0, 1)`; `rasterTransportInFront(depthSample, depthFragment)` =
  `depthSample * (1 - 1e-3) > depthFragment` (reverse-Z: larger is nearer; with the infinite projection
  `z_view = near / depth`, this is `z_sample < z_fragment * (1 - 1e-3)`, step 5 of ticket 25). Doctests: the S5
  table of ticket 25 and the depth relation for near = 0.1.
- `shaders/raster_transport.h` and `transparencyShade` (volume fragments only; thin-walled fragments never
  enter): (1) `uv_r` from ticket 27; (2) on screen and `rasterTransportInFront(copy.read(texel(uv_r)),
  in.position.z)` -> `uv_r = uv_0`, weight 1; (3) `w = rasterTransportEdgeWeight(...)`;
  `bgR = w * pyramid.sample(clamp(uv_r, 0, 1), lod) + (1 - w) * L_env`, with `L_env` the radiance
  `shadeSurface` used for the same term (`physicalGI ? environment : hemisphere(direction)`,
  `shaders/material_shading.h:1279`), `direction` the refracted direction.
- Capture seam: `--capture-linear-signal opaque-depth` (15), next to the signals of ticket 23
  (`src/core/launch_options.cpp:737-748`).
- Pipelines: 1 compute descriptor (`opaque_depth_copy`); the Transparency fragments change code only
  (same descriptors). Targeted archive update `--constant 28 --function opaque_depth_copy`.
- Report (`transparency`): `opaque_depth_bytes` (0 when absent). Support table: unchanged (id
  `offscreen_exit_uses_declared_environment_with_edge_fade` of ticket 03); the foreground rule and the two
  numbers (0.05, 1e-3) are added to that entry's text in `docs/` by the handoff.
- Consumers: ticket 28 (path length from the same copy), ticket 29 (per-channel exit points).

Fixture (ticket 25b): `ras-foreground` (slab 1.6 x 1.2 x 0.1 m at (0, 1, 0), yaw 40 degrees, 0.5 m world
thickness, ior 1.5, roughness 0.15; opaque emissive post 0.15 x 1.6 x 0.15 m of radiance 4.0 at (0.2, 1, 1.0);
2.0 / 1.0 checker at z = -3) and `ras-offscreen` (slab 2.0 x 1.6 x 0.05 m at (3.2, 1.0, -0.3), yaw -105
degrees, 2.0 m world thickness, ior 1.5, roughness 0; wide checker: cells of 0.8 m, x in [-9.6, 9.6], y in
[-2.4, 10.4], so the right screen edge shows radiance 2.0 or 1.0 and never the environment). Environment 0.5,
no light, camera (0, 1, 4) -> (0, 1, 0), fov_y 60 degrees, 1280x720, 8 frames, capture frame 7, seed 1.
Pre-measurement assertions by the reference (no engine image involved): `ras-offscreen` has >= 5 000 ROI
pixels with an off-screen exit point and >= 2 000 in the fade band; `ras-foreground` has >= 1 500 ROI pixels
whose refracted texel is on the post.

F16 path matrix:
- meshlet: RAS-5 on `ras-offscreen@fallback`; RAS-1 on `ras-foreground@model`.
- indexed overflow: both rigs with `--debug-meshlets 1 --debug-meshlets-corrupt count`: same thresholds. This
  is the column that the depth copy exists for: with the Hi-Z as source the post would be missing from the
  depth in an overflow frame; the variant must be run before the Hi-Z idea is ever revisited.
- forced Apple9: both rigs, `--force-family apple9 --pipeline-sync`: 0 ULP against native.
- --rt on/off: gates at `--rt off`; `ras-foreground@rt`: RAS-1 thresholds with that run's `opaque` capture.
- reconstruction: native = gates. MetalFX temporal (unlit path): `ras-offscreen` with `--upscaler temporal`:
  RAS-5 thresholds on the pre-upscale capture (jittered matrix in the reference). MetalFX denoised: N/A — 21.
- fog/atmosphere/clouds: `ras-offscreen@atmosphere` (`--atmosphere on`): `L_env` stays the declared constant
  environment while the pyramid holds the sky: the seam between sample and fallback is measured and
  published (declared: the fallback is not the sky), no gate.
- mirrored instances: `ras-foreground@mirrored`: 0 px against the rig.
- runtime activation: a thin-walled-only scene gains a volume material (hitch script of ticket 22): the copy
  appears with one graph compile, allocation counted outside the measured frames, `hitches 0`.
- partial render: N/A. async-compute and graph-transients: both rigs with each flag, 0 ULP.
- scenes without the feature: `opaque_depth_bytes == 0`, the kernel is not requested; thin-walled rigs of
  ticket 26 are 0 ULP against ticket 27 (no depth read, weight 1).

Reference: `tools/f16_raster_reference.py render` (ticket 25, steps 4, 5 and 7; controls `no-foreground-test`,
`edge-clamp`, `lod-zero`); the foreground depth of the reference comes from its own ray cast, the engine's
`opaque-depth` capture is compared with it as a cross-check (every pixel, relative 1e-5). Deterministic.

Gates (decision 12, verbatim; frozen):
- [ ] RAS-5 missing background — the declared fallback (environment along the refracted direction, edge
      fade); `e` over pixels whose exit point is off screen; p99 <= 2 % — negative control: fallback replaced
      by edge clamping (`edge-clamp`; expected: the clamped sample is 2.0 or 1.0 against the environment 0.5,
      an error of 100 % or more on every ROI pixel).
- [ ] RAS-1 model — independent Python implementation of the declared model applied to the engine's opaque
      capture and its own pyramid; `e` over the glass mask minus a 2-pixel band; mean <= 0.5 %, p99 <= 2 % —
      negative control: level of detail forced to 0 on a rough fixture (`ras-foreground`, roughness 0.15,
      level of detail 1.18).
Ticket-specific acceptance:
- [ ] `ras-foreground@model` with the reference control `no-foreground-test` exceeds the RAS-1 bound
      (proposed extra control, 25b).
- [ ] `ras-offscreen@model` (RAS-1 metric over the whole mask, fade band included): reported; gated only if
      the planner accepts `edge-clamp` as its control.
- [ ] `opaque-depth` capture equals the reference's ray-cast depth (relative 1e-5) on `ras-foreground`, in
      the meshlet run and in the forced-overflow run.
- [ ] memory: copy = 7.91 MiB at 1920x1080; pyramid + copy = 29.0 MiB, above the 24 MiB of decision 13 —
      reported to the owner as a budget finding, not silently accepted (see Proposed additions).

Feasibility: RAS-5: on the ROI both sides evaluate `R + T * L_env` in closed form (no pyramid tap, w = 0):
float32 against double. The classification "off screen" is made by the reference; a pixel within float error
of the edge has w near 0 on both sides (the weight is continuous), so no pixel flips. RAS-1 on
`ras-foreground`: the decision is a depth comparison with a 1e-3 margin while the post is at half the slab's
depth: no pixel is near the threshold except on the post's silhouette in the refracted image, where a
texel-level disagreement moves the sample between two valid colours; that set is about one pixel wide along
1.6 m (250 px): below 1 % of the mask, inside p99 only if it stays under 1 % — the pre-measurement counts it
and the rig is widened (larger slab) if it does not.

Identity: 0 px on every existing check; 0 ULP on the thin-walled rigs and on `ras-absorption` against ticket 27
(uniform backdrop, on-screen exit points far from the edges: weight exactly 1, no foreground).
`ras-volume-slab` may change where exit points fall in the fade band: asserted by the reference to be none.
Determinism: bit-reproducible with `--rt off`.
Cost: one dispatch of 2.07 M texels at 1080p (about 0.03 ms) and 7.91 MiB while present; per volume fragment
one depth read and a few scalar operations. The pyramid budget of decision 13 (<= 0.50 ms, <= 24 MiB) is
re-measured with the copy: time expected inside, memory 29.0 MiB outside. D2 band: run once (no Sponza code).
No GPU struct growth.

Commands (GPU lock; every capture `--pipeline-sync`, `fallbackDraws == 0`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure`;
  `cmake --build build/linux --target metal_syntax_check`.
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run
  --expect green --only ras-offscreen@fallback --only ras-foreground@model --only ras-volume-slab@model --only
  ras-absorption --only ras-thin-rough@model --out build/f16-check` (about 1 min GPU), then `@overflow @apple9
  @rt @mirrored`.
- depth cross-check: the rig once more with `--capture-linear-signal opaque-depth`; `python3 -I
  tools/f16_raster_reference.py render SNAPSHOT --compare-depth depth.pfm`.
- targeted archive update (ticket 23 recipe) with `--constant 28 --function opaque_depth_copy`;
  `tools/archive_check.sh`, `tools/hitch_check.sh`; `python3 tools/gpu_lock.py tools/visual_check.sh build/release
  build/reference-f16-base` (three modes); `python3 -I tools/f16_band.py run --out build/f16-band/t27b --arm
  base=build/f16-base/phosphor --arm new=build/release/phosphor`.

Timebox and fallback: 1 day. Half a day of it may test whether Metal 4 lets the fragment stage sample the
texture bound as the pass's read-only depth attachment (it would remove the copy and its 7.91 MiB); adopted
only if the validation layers are silent and the image is identical on the native and forced-Apple9 paths,
otherwise the copy stays. No other fallback.

Out of this ticket: liquids' path length from the same copy (28); dispersion (29); particles' soft fade and
collision depth (33-35 choose their own source; this ticket's finding about the Hi-Z in overflow frames
applies to them); probes as the fallback radiance (candidate; decision 06 excludes probes on transparent
fragments).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` (auto) and Sponza
D2 have no raster-transport volume material: the copy and its kernel are absent (report field 0, pipeline
request count unchanged), 0 px, 0 ms.

## Proposed additions (for the planner)
- Budget: "Opaque colour pyramid at 1080p <= 24 MiB" (decision 13) cannot hold together with a full-resolution
  opaque depth for volume and liquid materials (29.0 MiB). Options: raise the budget for scenes with such
  materials; or accept the half-resolution farthest Hi-Z with its two declared defects (2x2 farthest depth,
  wrong in indexed-overflow frames).
- Controls `no-foreground-test` (RAS-1 on `ras-foreground`) and `edge-clamp` (RAS-1 on `ras-offscreen`).
- The fade also applies to valid samples within 5 % of a screen edge (volume glass near the border blends
  towards the environment): declared here; decision 07 gives no number.
